
import random
from ai_generator.generators.company_generator import CompanyGenerator
from ai_generator.utils.sample_data import COMPANY_NAMES, INDUSTRIES, COUNTRIES


def generate_companies(n=100):
    created = 0

    for i in range(n):
        name = f"{random.choice(COMPANY_NAMES)} {i+1}"
        industry = random.choice(INDUSTRIES)
        country, currency = random.choice(COUNTRIES)

        admin_name = f"Admin User {i+1}"
        admin_email = f"admin{i+1}@{name.replace(' ', '').lower()}.com"

        try:
            CompanyGenerator.create_company(
                company_name=name,
                industry=industry,
                country=country,
                currency=currency,
                admin_name=admin_name,
                admin_email=admin_email
            )
            created += 1
            print(f"✅ Created company {created}: {name}")

        except Exception as e:
            print(f"❌ Failed to create company {name}: {e}")

    print(f"\n🎉 DONE — {created}/{n} companies created successfully")


if __name__ == "__main__":
    generate_companies(100)
