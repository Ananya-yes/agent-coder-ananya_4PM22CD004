import pandas as pd
import pdfplumber
import re
from datetime import datetime

class ICICIParser:
    def __init__(self):
        self.date_formats = ['%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d', '%d %b %Y', '%d %B %Y']
        self.amount_pattern = r'\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?'
        
    def parse(self, pdf_path: str) -> pd.DataFrame:
        """Parse ICICI statement PDF and return standardized DataFrame"""
        try:
            # Extract text from all pages
            text_content = self._extract_pdf_text(pdf_path)
            
            if not text_content.strip():
                return self._empty_dataframe()
            
            # Process transactions automatically
            transactions = self._process_transactions(text_content)
            
            if not transactions:
                return self._empty_dataframe()
            
            # Create and return DataFrame
            df = pd.DataFrame(transactions)
            return df[['date', 'description', 'debit', 'credit', 'balance']]
            
        except Exception as e:
            return self._empty_dataframe()
    
    def _extract_pdf_text(self, pdf_path):
        """Extract text from all PDF pages"""
        with pdfplumber.open(pdf_path) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
    
    def _process_transactions(self, text):
        """Process text and extract transaction records automatically"""
        lines = text.split('\n')
        transactions = []
        running_balance = 0.0
        
        for line in lines:
            line = line.strip()
            if not line or len(line) < 10:
                continue
            
            # Skip header lines automatically
            if self._is_header_line(line):
                # Extract opening balance if present
                balance_match = re.search(self.amount_pattern, line)
                if balance_match and 'opening' in line.lower():
                    running_balance = float(balance_match.group().replace(',', ''))
                continue
            
            # Extract transaction automatically
            transaction = self._extract_transaction(line)
            if transaction:
                # Calculate balance automatically
                credit_amt = float(transaction['credit']) if transaction['credit'] else 0.0
                debit_amt = float(transaction['debit']) if transaction['debit'] else 0.0
                running_balance = running_balance + credit_amt - debit_amt
                transaction['balance'] = f"{running_balance:.2f}"
                
                transactions.append(transaction)
        
        return transactions
    
    def _is_header_line(self, line):
        """Automatically detect header or non-transaction lines"""
        headers = [
            'date', 'particulars', 'description', 'withdrawals', 'deposits',
            'balance', 'statement', 'account', 'opening', 'closing', 'branch',
            'customer', 'period', 'total', 'instrument'
        ]
        line_lower = line.lower()
        return any(header in line_lower for header in headers)
    
    def _extract_transaction(self, line):
        """Automatically extract transaction details from line"""
        try:
            # Find date automatically
            date_match = re.search(r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})', line)
            if not date_match:
                return None
            
            date_str = date_match.group(1)
            
            # Find amounts automatically
            amounts = re.findall(self.amount_pattern, line)
            if not amounts:
                return None
            
            # Extract description automatically
            description = line.replace(date_str, '', 1)
            for amount in amounts:
                description = description.replace(amount, '', 1)
            
            # Clean description automatically
            description = re.sub(r'\s+', ' ', description).strip()[:80]
            
            if not description or len(description) < 3:
                description = "Transaction"
            
            # Classify transaction automatically
            debit, credit = self._classify_transaction(description, amounts[0])
            
            return {
                'date': self._standardize_date(date_str),
                'description': description,
                'debit': debit if debit else '',
                'credit': credit if credit else ''
            }
            
        except Exception:
            return None
    
    def _classify_transaction(self, description, amount):
        """Automatically classify transaction as debit or credit"""
        desc_lower = description.lower()
        cleaned_amount = amount.replace(',', '')
        
        # Credit indicators (money coming in)
        credit_keywords = [
            'deposit', 'credit', 'salary', 'interest', 'dividend', 'refund',
            'reversal', 'cashback', 'reward', 'received', 'incoming', 'credited',
            'transfer in', 'cash deposit', 'rtgs credit', 'neft credit'
        ]
        
        # Debit indicators (money going out)
        debit_keywords = [
            'withdrawal', 'payment', 'purchase', 'debit', 'charge', 'fee',
            'transfer', 'bill', 'emi', 'loan', 'atm', 'pos', 'upi', 'debited',
            'cash withdrawal', 'transfer out', 'online payment', 'card payment'
        ]
        
        # Automatic classification
        is_credit = any(keyword in desc_lower for keyword in credit_keywords)
        is_debit = any(keyword in desc_lower for keyword in debit_keywords)
        
        if is_credit:
            return ('', cleaned_amount)
        elif is_debit:
            return (cleaned_amount, '')
        else:
            # Default heuristic - automatic decision
            payment_indicators = ['to', 'pay', '@', 'merchant', 'bill']
            if any(indicator in desc_lower for indicator in payment_indicators):
                return (cleaned_amount, '')
            else:
                return ('', cleaned_amount)
    
    def _standardize_date(self, date_str):
        """Automatically convert date to YYYY-MM-DD format"""
        try:
            for fmt in self.date_formats:
                try:
                    date_obj = datetime.strptime(date_str, fmt)
                    return date_obj.strftime('%Y-%m-%d')
                except ValueError:
                    continue
            return date_str
        except:
            return '2024-01-01'
    
    def _empty_dataframe(self):
        """Return empty DataFrame with correct schema"""
        return pd.DataFrame(columns=['date', 'description', 'debit', 'credit', 'balance'])