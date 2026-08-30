import sqlite3
import os
import random

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'farmbranch.db')

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 1. Add the new columns
try:
    cursor.execute("ALTER TABLE buyers ADD COLUMN total_orders INTEGER DEFAULT 0;")
    cursor.execute("ALTER TABLE buyers ADD COLUMN successful_orders INTEGER DEFAULT 0;")
    print("Columns 'total_orders' and 'successful_orders' added successfully.")
except sqlite3.OperationalError as e:
    print(f"Notice: {e} (Columns likely already exist)")

# 2. Update existing records with random values
cursor.execute("SELECT buyer_id FROM buyers;")
existing_buyers = cursor.fetchall()

for (b_id,) in existing_buyers:
    total = random.randint(10, 100)
    successful = random.randint(5, total) # Ensure successful <= total
    
    cursor.execute("""
        UPDATE buyers 
        SET total_orders = ?, successful_orders = ? 
        WHERE buyer_id = ?
    """, (total, successful, b_id))

print(f"Successfully updated {len(existing_buyers)} existing buyers with random order data.")

# 3. Insert additional diverse buyers for AI scoring algorithm testing
additional_buyers = [
    ("MANDI-TN-2026-9047", "Kongu Organic Agro Traders", "+91 98400 71111", "Pollachi Rural, Coimbatore", "Coconut / Copra", 2950.0, 10.6600, 77.0100, "123456", 1, 50, 48),
    ("MANDI-TN-2026-9048", "Madurai Spice & Grain Hub", "+91 98400 82222", "Thirumangalam, Madurai", "Cotton", 6900.0, 9.8500, 77.9800, "123456", 1, 15, 9),
    ("MANDI-TN-2026-9049", "Cauvery Modern Rice Mill", "+91 98400 93333", "Srirangam, Trichy", "Ponni Paddy", 2700.0, 10.8500, 78.6000, "123456", 1, 95, 90),
    ("MANDI-TN-2026-9050", "Salem District Starch Factory", "+91 98400 04444", "Omalur, Salem", "Tapioca (Cassava)", 1600.0, 11.7300, 78.0700, "123456", 1, 30, 25),
    ("MANDI-TN-2026-9051", "Delta Agro Processors", "+91 98400 15555", "Kumbakonam, Thanjavur", "Kuruvai Paddy", 2600.0, 10.9600, 79.3800, "123456", 1, 60, 58),
    ("MANDI-TN-2026-9052", "Global Fresh Exports", "+91 98400 26666", "Perundurai, Erode", "Banana (Grand Naine)", 2550.0, 11.2700, 77.5800, "123456", 1, 5, 2)
]

cursor.executemany("""
    INSERT OR IGNORE INTO buyers (unique_license_id, name, phone, location, crop_demanded, buyer_max_bid, latitude, longitude, otp_secret, is_verified, total_orders, successful_orders)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", additional_buyers)

conn.commit()
conn.close()

print("Successfully inserted new diverse buyers. Database update complete!")