from collections import defaultdict
from io import BytesIO
from sys import argv
from zipfile import ZipFile

from openpyxl import load_workbook

book = load_workbook(BytesIO(ZipFile(argv[1]).read('Online Retail.xlsx')), read_only=True)
orders = defaultdict(float)
for invoice, _, _, qty, date, price, *_ in book.active.iter_rows(min_row=2, values_only=True):
    if str(invoice).isdigit() and qty > 0 and price > 0:
        orders[date, str(invoice)] += qty * price
with open('orders.csv', 'w') as f:
    print('date,gbp', file=f)
    for (date, _), total in sorted(orders.items()):
        print(f'{date.date()},{total:.2f}', file=f)
