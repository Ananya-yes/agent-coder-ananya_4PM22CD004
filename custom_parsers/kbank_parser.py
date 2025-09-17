import pandas as pd
import pdfplumber
import re
from datetime import datetime

class KBANKParser:
    def __init__(self):
        self.date_formats = ['%d-%m-%Y', '%d-%m-%y', '%d/%m/%Y', '%d/%m/%y', '%Y-%m-%d']
        self.amount_pattern = r'\d{1,3}(,\d{3})*(\.\d{1,2})?'

    def parse(self, pdf_path: str) -> pd.DataFrame:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ''
                for page in pdf.pages:
                    text += page.extract_text()
                lines = text.split('\n')
                data = []
                balance = 0
                for line in lines:
                    if line.strip() and not line.startswith('Date'):
                        match = re.search(r'\d{1,2}-\d{1,2}-\d{4}', line)
                        if match:
                            date = datetime.strptime(match.group(), self.date_formats[0]).strftime('%Y-%m-%d')
                            match = re.search(self.amount_pattern, line)
                            if match:
                                amount = float(match.group().replace(',', ''))
                                if 'Withdrawals' in line:
                                    debit = amount
                                    credit = 0
                                elif 'Deposits' in line:
                                    debit = 0
                                    credit = amount
                                else:
                                    debit = 0
                                    credit = 0
                                balance += credit - debit
                                data.append([date, line, debit, credit, balance])
                df = pd.DataFrame(data, columns=['date', 'description', 'debit', 'credit', 'balance'])
                return df
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return pd.DataFrame()