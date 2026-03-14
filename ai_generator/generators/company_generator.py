import uuid
from datetime import datetime
from ai_generator.utils.db import get_db_connection


class CompanyGenerator:
    """
    Creates a fully initialized company (tenant)
    """

    @staticmethod
    def create_company(
        company_name: str,
        industry: str,
        country: str,
        currency: str,
        admin_name: str,
        admin_email: str
    ) -> str:

        company_id = str(uuid.uuid4())
        branch_id = str(uuid.uuid4())
        user_id = str(uuid.uuid4())

        with get_db_connection() as conn:
            cursor = conn.cursor()

            # 1️⃣ Create Company
            cursor.execute("""
                INSERT INTO companies (
                    company_id, company_name, industry, country,
                    currency, is_active, created_at
                ) VALUES (%s, %s, %s, %s, %s, TRUE, %s)
            """, (
                company_id,
                company_name,
                industry,
                country,
                currency,
                datetime.utcnow()
            ))

            # 2️⃣ Create Main Branch
            cursor.execute("""
                INSERT INTO branches (
                    branch_id, company_id, branch_name, is_active
                ) VALUES (%s, %s, %s, TRUE)
            """, (
                branch_id,
                company_id,
                "Main Branch"
            ))

            # 3️⃣ Ensure Owner Role Exists
            cursor.execute("""
                SELECT role_id FROM roles WHERE role_name = 'Owner'
            """)
            role = cursor.fetchone()

            if role:
                role_id = role[0]  # already string from DB
            else:
                role_id = str(uuid.uuid4())
                cursor.execute("""
                    INSERT INTO roles (
                        role_id, role_name, permissions, created_at
                    ) VALUES (%s, %s, %s, %s)
                """, (
                    role_id,
                    "Owner",
                    '{"full_access": true, "ai_control": true}',
                    datetime.utcnow()
                ))

            # 4️⃣ Create Admin User
            cursor.execute("""
                INSERT INTO users (
                    user_id, company_id, branch_id,
                    full_name, email, password_hash,
                    role_id, is_active
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE)
            """, (
                user_id,
                company_id,
                branch_id,
                admin_name,
                admin_email,
                "CHANGE_ME_LATER",
                role_id
            ))

            # 5️⃣ Audit Log
            cursor.execute("""
                INSERT INTO audit_logs (
                    log_id, company_id, user_id, action,
                    entity_type, entity_id, timestamp, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                str(uuid.uuid4()),
                company_id,
                user_id,
                "COMPANY_CREATED",
                "Company",
                company_id,
                datetime.utcnow(),
                f'{{"company_name": "{company_name}"}}'
            ))

        return company_id
