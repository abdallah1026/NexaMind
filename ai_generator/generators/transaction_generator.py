import uuid
import random
import json
from datetime import datetime, timedelta, timezone
from ai_generator.utils.db import get_db_connection

class TransactionGenerator:
    """
    Generates financial transactions for all companies in the ERP system.
    """

    TRANSACTION_TYPES = ["debit", "credit"]
    DESCRIPTIONS = [
        "Payment for services",
        "Office supplies purchase",
        "Consulting fees",
        "Subscription renewal",
        "Salary payment",
        "Utility bill",
        "Equipment purchase",
        "Vendor reimbursement"
    ]

    @staticmethod
    def generate_transactions_for_company(company_id: str, num_transactions: int = 50):
        with get_db_connection() as conn:
            cursor = conn.cursor()

            # Fetch all active accounts
            cursor.execute("""
                SELECT account_id FROM accounts
                WHERE company_id = %s AND is_active = TRUE
            """, (company_id,))
            accounts = [row[0] for row in cursor.fetchall()]

            if not accounts:
                print(f"[WARN] No active accounts for company {company_id}")
                return

            # Fetch all vendors
            cursor.execute("""
                SELECT vendor_id FROM vendors
                WHERE company_id = %s AND is_active = TRUE
            """, (company_id,))
            vendors = [row[0] for row in cursor.fetchall()]

            # Fetch all active users
            cursor.execute("""
                SELECT user_id FROM users
                WHERE company_id = %s AND is_active = TRUE
            """, (company_id,))
            users = [row[0] for row in cursor.fetchall()]

            for _ in range(num_transactions):
                account_id = str(random.choice(accounts))
                vendor_id = str(random.choice(vendors)) if vendors else None
                user_id = str(random.choice(users)) if users else None
                txn_type = random.choice(TransactionGenerator.TRANSACTION_TYPES)
                amount = round(random.uniform(50, 5000), 2)
                description = random.choice(TransactionGenerator.DESCRIPTIONS)
                txn_date = datetime.now(timezone.utc) - timedelta(days=random.randint(0, 90))

                # AI metadata (for future ML/agent pipelines)
                metadata = {
                    "vendor_id": vendor_id,
                    "category_prediction": "unknown",
                    "fraud_risk_score": round(random.uniform(0, 1), 2)
                }

                # Insert transaction
                cursor.execute("""
                    INSERT INTO transactions (
                        transaction_id, company_id, account_id, amount, transaction_type,
                        description, transaction_date, created_by, created_at, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    str(uuid.uuid4()),
                    str(company_id),
                    account_id,
                    amount,
                    txn_type,
                    description,
                    txn_date,
                    user_id,
                    datetime.now(timezone.utc),
                    json.dumps(metadata)
                ))

                # Insert audit log
                cursor.execute("""
                    INSERT INTO audit_logs (
                        log_id, company_id, user_id, action, entity_type,
                        entity_id, timestamp, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    str(uuid.uuid4()),
                    str(company_id),
                    user_id,
                    "TRANSACTION_CREATED",
                    "Transaction",
                    str(uuid.uuid4()),
                    datetime.now(timezone.utc),
                    json.dumps({"amount": amount, "transaction_type": txn_type, "vendor_id": vendor_id})
                ))

        print(f"[INFO] Generated {num_transactions} transactions for company {company_id}")

    @staticmethod
    def generate_transactions_for_all_companies(transactions_per_company: int = 50):
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT company_id, company_name FROM companies WHERE is_active = TRUE")
            companies = cursor.fetchall()

            for company_id, company_name in companies:
                print(f"[INFO] Generating transactions for {company_name} ({company_id})")
                TransactionGenerator.generate_transactions_for_company(company_id, transactions_per_company)


if __name__ == "__main__":
    TransactionGenerator.generate_transactions_for_all_companies(transactions_per_company=50)
