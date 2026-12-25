import sqlite3

from pathlib import Path

db_path = Path(__file__).resolve().parents[1] / "data" / "app.db"

print(f"正在尝试连接数据库: {db_path}")

try:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
    tables = [row[0] for row in cursor.fetchall()]

    if not tables:
        print("数据库中没有用户表。")
    else:
        for table in tables:
            print(f"\n--- 表 {table} ---")

            cursor.execute(f"PRAGMA table_info({table});")
            columns = [col[1] for col in cursor.fetchall()]
            column_header = " | ".join(columns) if columns else "(无列信息)"
            print(column_header)
            print("-" * max(len(column_header), 10))

            cursor.execute(f"SELECT * FROM {table};")
            rows = cursor.fetchall()

            if not rows:
                print("(无数据)")
            else:
                for row in rows:
                    values = [str(row[col]) for col in columns]
                    print(" | ".join(values))

    conn.close()

except sqlite3.OperationalError as exc:
    print(f"\n数据库操作错误: {exc}。请检查表名或路径是否正确。")
except FileNotFoundError:
    print(f"\n文件未找到错误: 请再次确认数据库路径是否正确: {db_path}")