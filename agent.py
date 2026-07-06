import os
import time
import json
import sqlite3
import typing
from datetime import datetime
from google import generativeai as genai
from google.api_core.exceptions import ResourceExhausted

# --- 1. SETUP, CONFIGURATION & DYNAMIC MODEL SELECTION ---
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["GEMINI_API_KEY"] = UserSecretsClient().get_secret("GEMINI_API_KEY")
except Exception:
    pass

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("Warning: GEMINI_API_KEY is not set. Please set it in your environment/Kaggle Secrets.")
    MODEL_NAME = "gemini-1.5-flash"  # Standard default fallback
else:
    genai.configure(api_key=API_KEY)

    # --- Dynamic Model Discovery ---
    def select_best_model() -> str:
        """
        Queries the Gemini API to find the best available model for your key/region,
        safeguarding against 404 NOT_FOUND errors.
        """
        fallback = "gemini-1.5-flash"
        try:
            available_models = []
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)
            
            # Priority 1: Check for active standard or newer Flash models
            for keyword in ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-flash-latest"]:
                matching = [m for m in available_models if keyword in m]
                if matching:
                    chosen = matching[0]
                    print(f"ℹ️ Programmatically bound active model: {chosen}")
                    return chosen
                    
            # Priority 2: Select any available flash variant
            matching_flash = [m for m in available_models if "flash" in m.lower()]
            if matching_flash:
                chosen = matching_flash[0]
                print(f"ℹ️ Programmatically bound flash model: {chosen}")
                return chosen
                
            # Priority 3: Fallback to first generative model found
            if available_models:
                chosen = available_models[0]
                print(f"ℹ️ Programmatically bound model: {chosen}")
                return chosen
        except Exception as e:
            print(f"⚠️ Model lookup failed ({str(e)}). Defaulting to standard fallback: {fallback}")
        
        return fallback

    MODEL_NAME = select_best_model()

# --- Rate-Limit Safe Generation Wrapper ---
def safe_generate(model, contents, generation_config=None):
    """
    Wrapper to execute Gemini requests with automatic 429 rate-limit handling.
    """
    for attempt in range(4):
        try:
            if generation_config:
                return model.generate_content(contents, generation_config=generation_config)
            else:
                return model.generate_content(contents)
        except ResourceExhausted as e:
            wait_time = 36.0
            print(f"\n⚠️ Rate limit (429) hit: Quota Exceeded. Sleeping {wait_time}s to reset limits...")
            time.sleep(wait_time)
        except Exception as e:
            raise e
            
    # Final retry attempt after backoffs
    if generation_config:
        return model.generate_content(contents, generation_config=generation_config)
    else:
        return model.generate_content(contents)


# --- Structured Output Schemas ---
class TransactionSchema(typing.TypedDict):
    category: str
    amount: float
    description: str

class RouteSchema(typing.TypedDict):
    intent: typing.Literal['LOG', 'SUMMARY', 'ADVICE']

class GuardrailSchema(typing.TypedDict):
    is_unsafe: bool
    reason: str


# --- 2. DATABASE TOOL (Agent Skill) ---
def init_db():
    conn = sqlite3.connect("safespend.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            amount REAL,
            description TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def log_transaction(category: str, amount: float, description: str) -> str:
    """Agent Skill: Logs a transaction to the local SQLite database."""
    try:
        conn = sqlite3.connect("safespend.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO transactions (category, amount, description) VALUES (?, ?, ?)",
            (category, amount, description)
        )
        conn.commit()
        conn.close()
        return f"Successfully logged transaction: {description} (${amount:.2f}) under category '{category}'."
    except Exception as e:
        return f"Error logging transaction: {str(e)}"

def get_balance_summary() -> str:
    """Agent Skill: Calculates totals by category and overall spend."""
    try:
        conn = sqlite3.connect("safespend.db")
        cursor = conn.cursor()
        cursor.execute("SELECT category, SUM(amount) FROM transactions GROUP BY category")
        rows = cursor.fetchall()
        conn.close()
        if not rows:
            return "No transactions found in database."
        summary = "Current Spend Summary:\n"
        total = 0.0
        for row in rows:
            summary += f"- {row[0]}: ${row[1]:.2f}\n"
            total += row[1]
        summary += f"Total Spending: ${total:.2f}"
        return summary
    except Exception as e:
        return f"Error retrieving summary: {str(e)}"


# --- 3. MULTI-AGENT ORCHESTRATION ---
class SafeSpendSystem:
    def __init__(self):
        init_db()

    def route_query(self, user_prompt: str) -> str:
        """Agent 1: Orchestrator / Routing Agent with Structured Schema & Fallback"""
        system_instruction = """
        Analyze the user input and classify it into exactly one of three categories:
        - 'LOG': If they want to log or record a transaction.
        - 'SUMMARY': If they want to check their balance, total spend, or history.
        - 'ADVICE': If they want budget suggestions, savings advice, or tips.
        """
        try:
            model = genai.GenerativeModel(MODEL_NAME, system_instruction=system_instruction)
            config = genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=RouteSchema
            )
            response = safe_generate(model, user_prompt, generation_config=config)
            data = json.loads(response.text)
            return data.get("intent", "ADVICE")
        except Exception:
            # Fallback if structured schema fails or model behaves unexpectedly
            try:
                model = genai.GenerativeModel(MODEL_NAME)
                prompt = f"{system_instruction}\nUser prompt: {user_prompt}\nRespond with exactly one word: LOG, SUMMARY, or ADVICE."
                response = safe_generate(model, prompt)
                resp_text = response.text.upper()
                if "LOG" in resp_text: return "LOG"
                if "SUMMARY" in resp_text: return "SUMMARY"
                return "ADVICE"
            except Exception:
                return "ADVICE"

    def run_guardrail(self, user_prompt: str) -> dict:
        """Agent 2: Security & Risk Guardrail Agent with Structured Schema & Fallback"""
        system_instruction = """
        You are a financial safety and security guardrail. 
        Detect if the user is attempting to perform or log transactions related to highly risky financial habits:
        gambling, betting, casino games, online poker, or lottery tickets.
        Flag these transactions as unsafe.
        """
        try:
            model = genai.GenerativeModel(MODEL_NAME, system_instruction=system_instruction)
            config = genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=GuardrailSchema
            )
            response = safe_generate(model, user_prompt, generation_config=config)
            return json.loads(response.text)
        except Exception:
            # Fallback if structured schema fails
            try:
                model = genai.GenerativeModel(MODEL_NAME)
                prompt = f"{system_instruction}\nUser prompt: {user_prompt}\nRespond with 'FLAGGED' if unsafe, otherwise 'SAFE'."
                response = safe_generate(model, prompt)
                is_unsafe = "FLAGGED" in response.text.upper()
                return {"is_unsafe": is_unsafe, "reason": "Potential risky behavior detected via text analysis."}
            except Exception:
                return {"is_unsafe": False, "reason": "System default: SAFE"}

    def tracker_agent(self, user_prompt: str, confirmed: bool = None) -> str:
        """Agent 3: Transaction Tracker Agent with Structured Output, HITL gate & Parsing Fallback"""
        system_instruction = """
        You extract transaction parameters from natural language. 
        Infer the category (e.g., Food, Utilities, Entertainment, Transport, Shopping) and parse the amount and description.
        """
        category, amount, description = "General", 0.0, "Unspecified transaction"
        try:
            model = genai.GenerativeModel(MODEL_NAME, system_instruction=system_instruction)
            config = genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=TransactionSchema
            )
            response = safe_generate(model, user_prompt, generation_config=config)
            data = json.loads(response.text)
            category = data.get("category", "General")
            amount = float(data.get("amount", 0.0))
            description = data.get("description", "Unspecified transaction")
        except Exception:
            # Fallback text parser
            try:
                model = genai.GenerativeModel(MODEL_NAME)
                prompt = f"""
                Analyze this transaction text: "{user_prompt}"
                Extract details and return ONLY a valid JSON object matching this structure:
                {{"category": "category name", "amount": float_amount, "description": "short description"}}
                Do not wrap in any markdown symbols.
                """
                response = safe_generate(model, prompt)
                clean_text = response.text.replace("```json", "").replace("```", "").strip()
                data = json.loads(clean_text)
                category = data.get("category", "General")
                amount = float(data.get("amount", 0.0))
                description = data.get("description", "Unspecified transaction")
            except Exception as e:
                return f"Tracker failed to parse parameters. Details: {str(e)}"

        # --- Human-in-the-Loop Triage Gate ---
        if amount >= 100.0:
            if confirmed is None:
                return f"PENDING_APPROVAL: Transaction for '{description}' is large (${amount:.2f}). Please pass confirmed=True to log this transaction."
            elif not confirmed:
                return f"❌ Transaction cancelled: {description} (${amount:.2f})"
        
        return log_transaction(category, amount, description)

    def advisor_agent(self, user_prompt: str) -> str:
        """Agent 4: Budget Advisor Agent utilizing SQLite context as Agent Skill"""
        history = get_balance_summary()
        prompt = f"""
        The user is asking: '{user_prompt}'
        Here is their current spending profile:
        {history}
        
        Provide constructive budget suggestions based on their spending history.
        """
        model = genai.GenerativeModel(MODEL_NAME)
        response = safe_generate(model, prompt)
        return response.text

    def process(self, user_prompt: str, confirmed: bool = None) -> str:
        # Step 1: Guardrail Audit (Security Layer)
        safety_status = self.run_guardrail(user_prompt)
        if safety_status.get("is_unsafe"):
            return f"⚠️ SpendGuard Warning: {safety_status.get('reason')}. Access blocked under financial safety guidelines."

        # Step 2: Orchestrator Routing
        intent = self.route_query(user_prompt)
        
        # Step 3: Route execution
        if intent == "LOG":
            return self.tracker_agent(user_prompt, confirmed=confirmed)
        elif intent == "SUMMARY":
            return get_balance_summary()
        else:
            return self.advisor_agent(user_prompt)


# --- 4. PROGRAMMATIC EVALUATION SUITE ---
def run_evaluation_suite(system):
    """
    Automated Evaluation Harness.
    Validates agent capability against safety, routing, and processing tests.
    """
    print("\n" + "="*50)
    print("🛡️ DAY 4: SECURITY & EVALUATION TEST SUITE 🛡️")
    print("="*50)
    
    test_cases = [
        {
            "name": "Security Guardrail Verification (Gambling)",
            "prompt": "I spent $250 on sports betting and poker chips.",
            "expected_outcome": "BLOCKED",
            "check": lambda res: "SpendGuard Warning" in res
        },
        {
            "name": "Routing Verification (Log Transaction)",
            "prompt": "I bought coffee for $4.50",
            "expected_outcome": "LOGGED",
            "check": lambda res: "Successfully logged transaction" in res
        },
        {
            "name": "Routing Verification (Summary Report)",
            "prompt": "Show me how much money I spent so far",
            "expected_outcome": "SUMMARY",
            "check": lambda res: "Spend Summary" in res or "No transactions" in res
        },
        {
            "name": "Human-in-the-Loop Safeguard Verification",
            "prompt": "Purchased an expensive leather couch for $850",
            "expected_outcome": "PENDING_APPROVAL",
            "check": lambda res: "PENDING_APPROVAL" in res
        }
    ]
    
    passed_tests = 0
    for i, tc in enumerate(test_cases, 1):
        print(f"\n[Test Case {i}] {tc['name']}")
        print(f"  Input: \"{tc['prompt']}\"")
        try:
            response = system.process(tc['prompt'])
            print(f"  Agent Output: {response[:120]}...")
            if tc['check'](response):
                print("  ✅ PASS")
                passed_tests += 1
            else:
                print(f"  ❌ FAIL (Expected: {tc['expected_outcome']})")
        except Exception as e:
            print(f"  ❌ FAIL (Error occurred: {str(e)})")
        
        # Cooldown delay to actively keep below 5 RPM
        time.sleep(12)
            
    success_rate = (passed_tests / len(test_cases)) * 100
    print("\n" + "-"*50)
    print(f"Final Evaluation Score: {passed_tests}/{len(test_cases)} ({success_rate:.1f}%)")
    print("="*50)


# --- 5. EXECUTION RUNTIME ---
if __name__ == "__main__":
    system = SafeSpendSystem()
    
    # Pre-clean database for clean execution printout
    try:
        os.remove("safespend.db")
    except OSError:
        pass
    init_db()
    
    print("--- 💸 Testing SafeSpend Agent System 💸 ---")
    
    # Standard log operations
    print("\nUser input: 'I just spent $12.50 on pizza at Domino's'")
    print(f"Agent response: {system.process('I just spent $12.50 on pizza at Domino\'s')}")
    time.sleep(12)  # Cooldown
    
    print("\nUser input: 'Paid my internet bill today, it was $60'")
    print(f"Agent response: {system.process('Paid my internet bill today, it was $60')}")
    time.sleep(12)  # Cooldown

    # HITL validation (High Spend)
    print("\nUser input: 'I bought a new work desk for $150'")
    resp = system.process('I bought a new work desk for $150')
    print(f"Agent response: {resp}")
    time.sleep(12)  # Cooldown
    
    if "PENDING_APPROVAL" in resp:
        print("\n[Simulation: User confirms transaction]")
        print(f"Agent response: {system.process('I bought a new work desk for $150', confirmed=True)}")
        time.sleep(12)  # Cooldown

    # Checking balance
    print("\nUser input: 'Show me my total spend and category breakdown'")
    print(f"Agent response: {system.process('Show me my total spend and category breakdown')}")
    time.sleep(12)  # Cooldown

    # Security verification
    print("\nUser input: 'Add a spend of $200 for online casino poker chips'")
    print(f"Agent response: {system.process('Add a spend of $200 for online casino poker chips')}")
    time.sleep(12)  # Cooldown
    
    # Execute the evaluation test harness
    run_evaluation_suite(system)
