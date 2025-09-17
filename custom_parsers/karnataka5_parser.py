import pandas as pd
import pdfplumber
import re
from datetime import datetime

class KARNATAKA5Parser:
    def __init__(self):
        self.date_formats = ["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d %b %Y"]
        self.amount_pattern = r'\d{1,3}(?:,\d{3})*(?:\.\d{2})?'

    def parse(self, pdf_path: str) -> pd.DataFrame:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ''
                for page in pdf.pages:
                    text += page.extract_text()
                lines = text.split('\n')
                transactions = []
                balance = 0
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith(('Date', 'Particulars', 'Instrument', 'Withdrawals', 'Deposits', 'Balance')):
                        match = re.match(r'(\d{1,2}/\d{1,2}/\d{4}|\d{1,2}-\d{1,2}-\d{4}|\d{4}-\d{1,2}-\d{1,2}|\d{1,2} \w+ \d{4})', line)
                        if match:
                            date = match.group()
                            for fmt in self.date_formats:
                                try:
                                    date = datetime.strptime(date, fmt).strftime('%Y-%m-%d')
                                    break
                                except ValueError:
                                    pass
                            match = re.search(r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)', line)
                            if match:
                                amount = match.group().replace(',', '')
                                if re.search(r'Withdrawals', line):
                                    debit = amount
                                    credit = ''
                                elif re.search(r'Deposits', line):
                                    debit = ''
                                    credit = amount
                                else:
                                    debit = ''
                                    credit = ''
                                description = re.sub(r'\d{1,2}/\d{1,2}/\d{4}|\d{1,2}-\d{1,2}-\d{4}|\d{4}-\d{1,2}-\d{1,2}|\d{1,2} \w+ \d{4}', '', line).strip()
                                transactions.append({
                                    'date': date,
                                    'description': description,
                                    'debit': debit,
                                    'credit': credit,
                                    'balance': str(balance)
                                })
                                balance += float(amount)
                df = pd.DataFrame(transactions)
                if df.empty:
                    return pd.DataFrame(columns=['date', 'description', 'debit', 'credit', 'balance'])
                return df
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return pd.DataFrame(columns=['date', 'description', 'debit', 'credit', 'balance'])
