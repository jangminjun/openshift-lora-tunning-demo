#!/usr/bin/env python3
"""라이브 데모용 한국어 쇼핑몰 SQLite DB 생성 (표준 라이브러리만 사용, 시드 고정).

python data/sql/build_shop_db.py /tmp/shop.sqlite
- 고객 2,000 / 상품 300 / 주문 20,000
- 데모 기준일(DEMO_TODAY) 새벽 02:40~03:30 에 '결제실패' 주문을 몰아 넣는다 (시나리오 2 T4 장면).
"""
import random
import sqlite3
import sys
from datetime import datetime, timedelta

DEMO_TODAY = "2026-12-10"
SCHEMA = """
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, grade TEXT, region TEXT, joined_at DATE);
CREATE TABLE products  (product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, price INTEGER);
CREATE TABLE orders    (order_id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_at DATETIME, status TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price INTEGER);
""".strip()

LAST = list("김이박최정강조윤장임한오서신권황안송류홍")
FIRST = ["민준", "서연", "도윤", "하은", "지호", "수아", "예준", "지우", "시우", "서윤", "하늘", "서준", "지민", "유진", "현우", "다은"]
REGIONS = ["서울", "경기", "부산", "대구", "인천", "광주", "대전", "제주"]
GRADES = ["VIP", "골드", "실버", "일반"]
CATS = {"전자기기": ["노트북", "모니터", "키보드", "마우스", "이어폰"], "의류": ["티셔츠", "청바지", "패딩", "운동화"],
        "식품": ["커피원두", "견과류", "생수", "라면"], "도서": ["소설", "IT도서", "에세이"], "생활용품": ["세제", "수건", "텀블러"]}
STATUS = ["결제완료", "배송중", "배송완료", "배송완료", "배송완료", "취소", "반품", "결제실패"]


def build(path: str, seed: int = 20261210) -> None:
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript("DROP TABLE IF EXISTS customers; DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS orders; DROP TABLE IF EXISTS order_items;")
    con.executescript(SCHEMA)
    start = datetime(2024, 1, 1)
    custs = [(i, rng.choice(LAST) + rng.choice(FIRST), rng.choices(GRADES, [1, 2, 3, 6])[0], rng.choice(REGIONS),
              (start + timedelta(days=rng.randint(0, 900))).strftime("%Y-%m-%d")) for i in range(1, 2001)]
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", custs)
    prods, pid = [], 1
    for cat, items in CATS.items():
        for _ in range(60):
            prods.append((pid, f"{rng.choice(['프리미엄', '베이직', '스마트', '에코', '클래식'])} {rng.choice(items)} {pid}", cat,
                          rng.randrange(5_000, 2_000_000 if cat == "전자기기" else 300_000, 1000)))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", prods)
    today = datetime.fromisoformat(DEMO_TODAY)
    orders, items, oid = [], [], 1
    for _ in range(20000):
        t = today - timedelta(days=rng.randint(1, 700), minutes=rng.randint(0, 1439))
        orders.append((oid, rng.randint(1, 2000), t.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(STATUS)))
        oid += 1
    # 데모 장면: 오늘 02:40~03:30 결제실패 급증 + 같은 시간대 정상 주문 일부
    for _ in range(137):
        t = today + timedelta(hours=2, minutes=40) + timedelta(seconds=rng.randint(0, 50 * 60))
        orders.append((oid, rng.randint(1, 2000), t.strftime("%Y-%m-%d %H:%M:%S"), "결제실패")); oid += 1
    for _ in range(21):
        t = today + timedelta(hours=2, minutes=40) + timedelta(seconds=rng.randint(0, 50 * 60))
        orders.append((oid, rng.randint(1, 2000), t.strftime("%Y-%m-%d %H:%M:%S"), "결제완료")); oid += 1
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    for o in orders:
        for p in rng.sample(prods, rng.randint(1, 3)):
            items.append((o[0], p[0], rng.randint(1, 4), p[3]))
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    con.commit()
    con.close()


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "shop.sqlite")
    print("ok")
