import pandas as pd
import pdfplumber
import re
from datetime import datetime

class KARNATAKAParser:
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
                data = []
                balance = 0
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith(('Date', 'Particulars', 'Instrument No', 'Withdrawals', 'Deposits', 'Balance')):
                        match = re.search(r'\d{1,2}/\d{1,2}/\d{4}', line)
                        if match:
                            date = datetime.strptime(match.group(), self.date_formats[0]).strftime('%Y-%m-%d')
                            match = re.search(self.amount_pattern, line)
                            if match:
                                amount = float(match.group().replace(',', ''))
                                if amount > 0:
                                    debit = amount
                                    credit = 0
                                else:
                                    debit = 0
                                    credit = -amount
                            else:
                                debit = 0
                                credit = 0
                            match = re.search(r'UPI:[^:]+:(.*)', line)
                            if match:
                                description = match.group(1)
                            else:
                                description = line
                            data.append([date, description, debit, credit, balance])
                            balance += credit - debit
                df = pd.DataFrame(data, columns=['date', 'description', 'debit', 'credit', 'balance'])
                return df
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return pd.DataFrame(columns=['date', 'description', 'debit', 'credit', 'balance'])
