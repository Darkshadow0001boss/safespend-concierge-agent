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
        Queries the Gemini API to find the best available model for your key/region.
        """
        fallback = "gemini-1.5-flash"
        try:
            available_models = []
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)
            
            for keyword in ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-flash-latest"]:
                matching = [m for m in available_models if keyword in m]
                if matching:
                    chosen = matching[0]
                    print(f"ℹ️ Programmatically bound active model: {chosen}")
                    return chosen
            
            matching_flash = [m for m in available_models if "flash" in m.lower()]
            if matching_flash:
                return matching_flash[0]
        except Exception as e:
            print(f"⚠️ Model lookup failed ({str(e)}). Defaulting to fallback: {fallback}")
        
        return fallback

    MODEL_NAME = select_best_model()

# --- Rate-Limit Safe Generation Wrapper ---
def safe_generate(model, contents, generation_config=None):
    """
    Wrapper to execute Gemini requests with automatic sliding-window reset (65s).
    """
    for attempt in range(4):
        try:
            if generation_config:
                return model.generate_content(contents, generation_config=generation_config)
            else:
                return model.generate_content(contents)
        except ResourceExhausted as e:
            wait_time = 65.0  # Guarantees the 60-second sliding window resets
            print(f"\n⚠️ Rate limit (429) hit. Sleeping {wait_time}s to reset sliding window...")
            time.sleep(wait_time)
        except Exception as e:
            raise e
            
    if generation_config:
        return model.generate_content(contents, generation_config=generation_config)
    else:
        return model.generate_content(contents)


# --- Structured Output Schema (Simplified & Focused) ---
class MultiAgentCoordinatorSchema(typing.TypedDict):
    is_unsafe: bool
    guardrail_reason: str
    intent: typing.Literal['LOG', 'SUMMARY', 'ADVICE']
    category: str
    amount: float
    description: str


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
        """
        Unified Entry Point. Runs Guardrails, Routing, and Parameter Extraction
        in exactly ONE model execution pass.
        """
        system_instruction = """
        You are the SafeSpend Multi-Agent Coordinator. You operate three virtual sub-agents simultaneously:
        
        1. Security Guardrail Agent: Detects high-risk financial activities (gambling, betting, lottery, casino games). 
           If detected, set 'is_unsafe' to true and detail the violation in 'guardrail_reason'.
        2. Routing Agent: Classifies user intent into exactly one of these:
           - 'LOG': If they want to record, add, or log a purchase, transaction, or spent amount (e.g. bought, spent, purchased, paid).
           - 'SUMMARY': If they want to check their balance, total spend, history, or list transactions.
           - 'ADVICE': If they want budgeting suggestions, tips, guidelines, or help.
           Save this in the 'intent' parameter (MUST be 'LOG', 'SUMMARY', or 'ADVICE').
        3. Parameter Extraction Agent: If the user wants to log a spend, extract:
           - 'category' (e.g., Food, Utilities, Shopping, Entertainment, Transport)
           - 'amount' (as float)
           - 'description' (short descriptive string)
        """

        try:
            model = genai.GenerativeModel(MODEL_NAME, system_instruction=system_instruction)
            config = genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=MultiAgentCoordinatorSchema
            )
            response = safe_generate(model, user_prompt, generation_config=config)
            data = json.loads(response.text)
        except Exception:
            # High-resiliency fallback parser if structured generation fails
            try:
                model = genai.GenerativeModel(MODEL_NAME)
                prompt = f"""
                {system_instruction}
                Analyze: "{user_prompt}"
                Respond ONLY with a valid JSON object matching:
                {{"is_unsafe": bool, "guardrail_reason": "string", "intent": "LOG"|"SUMMARY"|"ADVICE", "category": "string", "amount": float, "description": "string"}}
                """
                response = safe_generate(model, prompt)
                clean_text = response.text.replace("```json", "").replace("```", "").strip()
                data = json.loads(clean_text)
            except Exception as e:
                return f"System failed to coordinate sub-agents. Details: {str(e)}"

        # --- Sub-Agent Action Execution ---

        # Step 1: Guardrail enforcement
        if data.get("is_unsafe"):
            reason = data.get("guardrail_reason", "High-risk financial pattern detected.")
            return f"⚠️ SpendGuard Warning: {reason}. Access blocked under financial safety guidelines."

        # Normalize intent string to prevent routing mismatches
        intent = str(data.get("intent", "ADVICE")).strip().upper()

        # Step 2: Route execution
        if "LOG" in intent:
            category = data.get("category", "General")
            amount = float(data.get("amount", 0.0))
            description = data.get("description", "Unspecified transaction")

            # Human-in-the-Loop Triage Gate for large transactions
            if amount >= 100.0:
                if confirmed is None:
                    return f"PENDING_APPROVAL: Transaction for '{description}' is large (${amount:.2f}). Please pass confirmed=True to log this transaction."
                elif not confirmed:
                    return f"❌ Transaction cancelled: {description} (${amount:.2f})"

            return log_transaction(category, amount, description)

        elif "SUMMARY" in intent:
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
        
        # Safe cooling-off period (15s) to guarantee total run stays below limit
        time.sleep(15)
            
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
    
    # Run the Evaluation Suite
    run_evaluation_suite(system)
