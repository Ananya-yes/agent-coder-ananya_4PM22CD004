import pandas as pd
import pdfplumber
import re
from datetime import datetime

class KRBANKParser:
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
                        match = re.search(r'(\d{1,2}-\d{1,2}-\d{2,4})', line)
                        if match:
                            date = match.group(0)
                            for date_format in self.date_formats:
                                try:
                                    date = datetime.strptime(date, date_format).strftime('%Y-%m-%d')
                                    break
                                except ValueError:
                                    pass
                        else:
                            continue
                        match = re.search(r'(\d{1,3}(,\d{3})*(\.\d{1,2})?)', line)
                        if match:
                            amount = match.group(0).replace(',', '')
                        else:
                            continue
                        description = line.replace(date, '').strip()
                        if 'Withdrawals' in description:
                            debit = amount
                            credit = ''
                        elif 'Deposits' in description:
                            debit = ''
                            credit = amount
                        else:
                            debit = ''
                            credit = ''
                        balance = float(amount) + balance
                        data.append({
                            'date': date,
                            'description': description,
                            'debit': debit,
                            'credit': credit,
                            'balance': balance
                        })
                df = pd.DataFrame(data)
                return df
        except Exception as e:
            print(f'Error parsing PDF: {str(e)}')
            return pd.DataFrame()