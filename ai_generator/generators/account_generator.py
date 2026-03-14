

import uuid
from datetime import datetime
from ai_generator.utils.db import get_db_connection
import json
from datetime import datetime, timezone

# Default COA template
DEFAULT_ACCOUNTS = {
    "Assets": [
        "Cash",
        "Bank",
        "Accounts Receivable",
        "Inventory",
        "Prepaid Expenses"
    ],
    "Liabilities": [
        "Accounts Payable",
        "Loans Payable",
        "Accrued Expenses"
    ],
    "Equity": [
        "Owner's Capital",
        "Retained Earnings"
    ],
    "Revenue": [
        "Sales Revenue",
        "Service Revenue"
    ],
    "Expenses": [
        "Cost of Goods Sold",
        "Salaries Expense",
        "Rent Expense",
        "Utilities Expense",
        "Marketing Expense",
        "Depreciation Expense"
    ]
}


class AccountGenerator:
    """
    Generates a full Chart of Accounts for each company
    """

    @staticmethod
    def generate_accounts_for_company(company_id: str):
        """
        Generates accounts for a single company
        """
        with get_db_connection() as conn:
            cursor = conn.cursor()

            for category, account_names in DEFAULT_ACCOUNTS.items():
                for account_name in account_names:
                    account_id = str(uuid.uuid4())

                    # AI-ready metadata (for future ML/AI features)
                    metadata = {
                        "category": category,
                        "ai_suggested": True,
                        "created_by": "account_generator",
                        "created_at": datetime.utcnow().isoformat()
                    }

                    cursor.execute("""
                        INSERT INTO accounts (
                            account_id,
                            company_id,
                            account_name,
                            account_type,
                            is_active,
                            created_at,
                            metadata
                        ) VALUES (%s, %s, %s, %s, TRUE, %s, %s)
                    """, (
                        account_id,
                        company_id,
                        account_name,
                        category,
                        datetime.now(timezone.utc),  # timezone-aware timestamp
                        json.dumps(metadata)  # store as JSON string
                    ))

            # Audit log for account creation
            log_id = str(uuid.uuid4())
            cursor.execute("""
                INSERT INTO audit_logs (
                    log_id,
                    company_id,
                    user_id,
                    action,
                    entity_type,
                    entity_id,
                    timestamp,
                    metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                log_id,
                company_id,
                None,  # system action, no user
                "ACCOUNTS_GENERATED",
                "Accounts",
                None,
                datetime.now(timezone.utc),
                json.dumps({
                    "company_id": company_id,
                    "total_accounts": sum(len(v) for v in DEFAULT_ACCOUNTS.values())
                })
            ))

        print(f"[SUCCESS] Generated {sum(len(v) for v in DEFAULT_ACCOUNTS.values())} accounts for company {company_id}")

    @staticmethod
    def generate_accounts_for_all_companies():
        """
        Generate accounts for all companies in the system
        """
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT company_id, company_name FROM companies")
            companies = cursor.fetchall()

        for company in companies:
            company_id, company_name = company
            print(f"[INFO] Generating accounts for {company_name} ({company_id})")
            AccountGenerator.generate_accounts_for_company(company_id)


if __name__ == "__main__":
    # Run for all companies
    AccountGenerator.generate_accounts_for_all_companies()
