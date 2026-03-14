# vendor_generator.py
import uuid
import random
import json
from datetime import datetime, timezone
from ai_generator.utils.db import get_db_connection

# Sample vendor categories and names for random generation
VENDOR_CATEGORIES = [
    "Office Supplies", "IT Services", "Logistics", "Manufacturing", "Consulting",
    "Marketing", "Software", "Hardware", "Maintenance", "HR Services"
]

VENDOR_NAMES = [
    "NextGen Solutions", "Alpha Tech", "Delta Corp", "Orion Soft", "Nova AI",
    "Visionary Labs", "Cognix AI", "Pioneer Group", "Gamma Corp", "Beta Systems"
]

class VendorGenerator:
    """Generates vendors for all companies, AI-ready and multi-company SaaS compatible."""

    @staticmethod
    def generate_vendor(company_id: uuid.UUID) -> dict:
        """Generate a single vendor dictionary."""
        vendor_id = uuid.uuid4()
        name = random.choice(VENDOR_NAMES) + f" {random.randint(1, 100)}"
        category = random.choice(VENDOR_CATEGORIES)
        email = f"{name.replace(' ', '').lower()}@vendor.com"
        phone = f"+1{random.randint(1000000000, 9999999999)}"
        address = f"{random.randint(1,999)} {random.choice(['Main St','Market Ave','Industrial Rd'])}, City"
        metadata = {
            "risk_score": round(random.uniform(0, 1), 2),
            "preferred": random.choice([True, False]),
            "category": category
        }

        return {
            "vendor_id": vendor_id,
            "company_id": company_id,
            "vendor_name": name,
            "category": category,
            "contact_email": email,
            "contact_phone": phone,
            "address": address,
            "is_active": True,
            "metadata": metadata,
            "created_at": datetime.now(timezone.utc)
        }

    @staticmethod
    def generate_vendors_for_company(company_id: uuid.UUID, count: int = 10):
        """Insert multiple vendors for a single company."""
        vendors = [VendorGenerator.generate_vendor(company_id) for _ in range(count)]

        with get_db_connection() as conn:
            cursor = conn.cursor()
            for v in vendors:
                cursor.execute("""
                    INSERT INTO vendors (
                        vendor_id, company_id, vendor_name, category,
                        contact_email, contact_phone, address,
                        is_active, metadata, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    str(v["vendor_id"]), str(v["company_id"]), v["vendor_name"], v["category"],
                    v["contact_email"], v["contact_phone"], v["address"],
                    v["is_active"], json.dumps(v["metadata"]), v["created_at"]
                ))

                # Audit log
                cursor.execute("""
                    INSERT INTO audit_logs (
                        log_id, company_id, user_id, action, entity_type, entity_id,
                        timestamp, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    str(uuid.uuid4()),
                    str(company_id),
                    None,
                    "VENDOR_CREATED",
                    "Vendor",
                    str(v["vendor_id"]),
                    datetime.now(timezone.utc),
                    json.dumps({"vendor_name": v["vendor_name"], "category": v["category"]})
                ))

        print(f"[INFO] Generated {count} vendors for company {company_id}")

    @staticmethod
    def generate_vendors_for_all_companies(vendors_per_company: int = 10):
        """Loop through all companies and generate vendors."""
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT company_id, company_name FROM companies WHERE is_active = TRUE")
            companies = cursor.fetchall()

        for company_id, company_name in companies:
            print(f"[INFO] Generating {vendors_per_company} vendors for {company_name} ({company_id})")
            VendorGenerator.generate_vendors_for_company(company_id, vendors_per_company)


# Run script
if __name__ == "__main__":
    VendorGenerator.generate_vendors_for_all_companies(vendors_per_company=10)
