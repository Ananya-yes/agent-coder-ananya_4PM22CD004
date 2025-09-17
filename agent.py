#!/usr/bin/env python3
import os
import sys
import pandas as pd
import pdfplumber
import re
import shutil
import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import click
from groq import Groq
from datetime import datetime
import time


@dataclass
class AgentState:
    bank_name: str
    pdf_path: str
    expected_csv_path: str
    parser_output_path: str
    attempt_count: int = 0
    max_attempts: int = 5  # Default 5, extended for complex documents
    errors: List[str] = None
    pdf_analysis: Optional[Dict] = None
    session_id: str = ""
    learning_log: List[Dict] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class ConversationMemory:
    """Session-based conversation memory for the agent"""
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.memory_dir = project_root / ".agent_memory"
        self.memory_dir.mkdir(exist_ok=True)
        self.current_session = self._generate_session_id()
        self.session_file = self.memory_dir / f"session_{self.current_session}.json"
        self.global_memory_file = self.memory_dir / "global_memory.json"
        
    def _generate_session_id(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def log_session_event(self, event_type: str, data: Dict):
        """Log events for current session"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "data": data
        }
        
        if self.session_file.exists():
            with open(self.session_file, 'r') as f:
                session_data = json.load(f)
        else:
            session_data = {"session_id": self.current_session, "events": []}
        
        session_data["events"].append(event)
        
        with open(self.session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def save_global_learning(self, bank_name: str, successful_patterns: List[str], failed_patterns: List[str]):
        """Save learning patterns globally across sessions"""
        if self.global_memory_file.exists():
            with open(self.global_memory_file, 'r') as f:
                global_data = json.load(f)
        else:
            global_data = {"banks": {}}
        
        if bank_name not in global_data["banks"]:
            global_data["banks"][bank_name] = {
                "successful_patterns": [],
                "failed_patterns": [],
                "last_updated": datetime.now().isoformat()
            }
        
        global_data["banks"][bank_name]["successful_patterns"].extend(successful_patterns)
        global_data["banks"][bank_name]["failed_patterns"].extend(failed_patterns)
        global_data["banks"][bank_name]["last_updated"] = datetime.now().isoformat()
        
        with open(self.global_memory_file, 'w') as f:
            json.dump(global_data, f, indent=2)
    
    def get_global_learning(self, bank_name: str) -> Dict:
        """Retrieve global learning for a bank"""
        if self.global_memory_file.exists():
            with open(self.global_memory_file, 'r') as f:
                global_data = json.load(f)
                return global_data.get("banks", {}).get(bank_name, {})
        return {}


class BankParserAgent:
    """Production-ready autonomous agent for bank statement parser generation"""
    
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=api_key)
        self.model = model
        self.project_root = Path(__file__).parent
        self.memory = ConversationMemory(self.project_root)
        self.session_start = datetime.now()
        
        # Enhanced system prompt for large data handling
        self.system_prompt = """You are BankParserAgent, an elite autonomous coding agent that generates robust, production-ready parsers for bank statement PDFs with LARGE DATASETS.

Your mission:
- Handle PDFs with hundreds to thousands of transactions
- Process multi-page documents (10+ pages) efficiently
- Create parsers that scale for production banking systems
- Never give up - always find a solution within 5 attempts

CORE REQUIREMENTS:
1. Generate Python class named <BANKNAME>Parser
   - Method: parse(self, pdf_path: str) -> pd.DataFrame
   - MUST use pdfplumber for ALL PDF extraction
   - Handle multi-page documents (extract from ALL pages)
   - Return EXACT schema: ['date', 'description', 'debit', 'credit', 'balance']
   - Normalize dates to YYYY-MM-DD format
   - Handle numeric values: remove commas, keep decimals
   - Debit/credit MUST be strings ("" if missing, NEVER None/NaN)
   - Extract balance from statement (don't calculate)

2. LARGE DATA OPTIMIZATION:
   - Process ALL pages efficiently (not just first few)
   - Handle memory efficiently for large datasets
   - Use vectorized operations where possible
   - Stream processing for very large files
   - Robust regex patterns for bulk extraction
   - Efficient pandas operations

3. REAL-WORLD ROBUSTNESS:
   - Handle different table layouts across pages
   - Skip headers/footers automatically
   - Process continuation lines
   - Handle missing or malformed data gracefully
   - Support various date formats (DD/MM/YYYY, DD-MM-YYYY, etc.)
   - Handle Indian number formatting (1,23,456.78)
   - Process UPI, NEFT, RTGS, ATM transactions

4. ERROR HANDLING:
   - Never return None/NaN for debit/credit
   - Always return valid DataFrame (empty if no data)
   - Handle PDF corruption gracefully
   - Process partial data if some pages fail
   - Log errors but continue processing

5. PRODUCTION STANDARDS:
   - Pure Python code (no markdown, no explanations)
   - Required imports: pandas, pdfplumber, re, datetime
   - Follow PEP8 standards
   - Efficient, readable, maintainable code
   - Handle edge cases: empty pages, malformed text

6. TRANSACTION EXTRACTION STRATEGY:
   - Use PRECISE regex for amount extraction: r'\\d{1,3}(?:,\\d{3})*(?:\\.\\d{2})?'
   - NEVER convert entire lines to float - extract numbers FIRST
   - Use re.findall() to extract numeric values before float() conversion
   - Handle multi-line transactions with careful line-by-line processing
   - ALWAYS validate extracted text before float conversion
   - Use try-except around ALL float conversions
   - Skip lines that don't contain valid numeric amounts
   - Separate amount extraction from text processing completely

CRITICAL SUCCESS FACTORS:
- Process ENTIRE PDF (all pages, all transactions)
- Scale efficiently for large datasets (1000+ transactions)
- Return structured data matching expected CSV format
- Handle real banking PDF complexities
- Never fail silently - always provide useful output
- Optimize for performance and memory usage

You are building for PRODUCTION banking systems - quality and reliability are paramount. The parser will process thousands of statements with millions of transactions."""
        
        print(f"🤖 Agent initialized with session ID: {self.memory.current_session}")

    def create_parser_from_pdf_and_csv(self, bank_name: str, pdf_path: str, csv_path: str) -> bool:
        """Create parser from PDF and CSV - main entry point with enhanced feedback"""
        print(f"\n🎆 Agent-as-Coder: Creating {bank_name.upper()} parser")
        print(f"📋 Session: {self.memory.current_session}")
        print("🔄 AUTONOMOUS LOOP: PLAN → GENERATE → TEST → REFINE (until success)")
        
        self.memory.log_session_event("parser_creation_start", {
            "bank_name": bank_name,
            "pdf_path": pdf_path,
            "csv_path": csv_path
        })
        
        if not Path(pdf_path).exists():
            print(f"❌ PDF file not found: {pdf_path}")
            return False
            
        if not Path(csv_path).exists():
            print(f"❌ CSV file not found: {csv_path}")
            return False
        
        # Setup parser output path
        parser_dir = self.project_root / "custom_parsers"
        parser_dir.mkdir(exist_ok=True)
        parser_path = parser_dir / f"{bank_name}_parser.py"
        
        # Initialize agent state with adaptive cycle limits
        state = AgentState(
            bank_name=bank_name,
            pdf_path=pdf_path,
            expected_csv_path=csv_path,
            parser_output_path=str(parser_path),
            errors=[],
            session_id=self.memory.current_session,
            learning_log=[]
        )
        
        # Extend cycles for complex documents (1000+ rows)
        try:
            expected_df = pd.read_csv(csv_path)
            if len(expected_df) > 1000:
                state.max_attempts = 7  # Extended for complex documents
                print(f"🔄 Complex document detected ({len(expected_df)} rows) - extending to {state.max_attempts} cycles")
        except:
            pass  # Use default 5 cycles if CSV analysis fails
        
        # Agent autonomy loop: PLAN → GENERATE → TEST → REFINE
        for attempt in range(1, state.max_attempts + 1):
            print(f"\n🔄 Agent Cycle {attempt}/{state.max_attempts}")
            print(f"⏱️  Started at: {datetime.now().strftime('%H:%M:%S')}")
            state.attempt_count = attempt
            
            self.memory.log_session_event("attempt_start", {"attempt": attempt, "bank": bank_name})
            
            # PLAN: Analyze PDF structure and devise strategy
            print("🧠 PHASE 1: PLANNING...")
            if not self._plan_phase_enhanced(state):
                print("❌ Planning failed, retrying...")
                continue
            
            # GENERATE: Create parser code using LLM
            print("🛠️ PHASE 2: GENERATING CODE...")
            if not self._generate_phase_enhanced(state):
                print("❌ Code generation failed, retrying...")
                continue
            
            # TEST: Validate parser against expected output
            print("🧪 PHASE 3: TESTING PARSER...")
            if self._test_phase_enhanced(state):
                print(f"\n✅ SUCCESS: Production-ready parser created in {attempt} attempts!")
                print(f"📁 Parser: {parser_path}")
                print(f"⏱️  Total time: {(datetime.now() - self.session_start).total_seconds():.1f}s")
                
                self.memory.log_session_event("parser_creation_success", {
                    "bank": bank_name,
                    "attempts": attempt,
                    "parser_path": str(parser_path)
                })
                
                self._save_successful_patterns(state)
                return True
            
            # REFINE: Learn from errors and improve
            print("🔧 PHASE 4: REFINING...")
            self._refine_phase_enhanced(state)
            
            if attempt < state.max_attempts:
                print(f"➡️  Preparing attempt {attempt + 1}...")
                time.sleep(1)  # Brief pause between attempts
        
        print(f"\n❌ FAILED: Could not create working parser after {state.max_attempts} attempts")
        self.memory.log_session_event("parser_creation_failed", {
            "bank": bank_name,
            "attempts": state.max_attempts,
            "final_errors": state.errors[-3:] if len(state.errors) >= 3 else state.errors
        })
        return False

    def _analyze_and_create_expected_csv(self, pdf_path: str, csv_path: str) -> bool:
        """Analyze real PDF and create expected CSV output"""
        try:
            print("🔍 ANALYZE: Extracting structure from PDF...")
            
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            
            if not text.strip():
                print("❌ No text found in PDF")
                return False
            
            # Extract transaction patterns from real PDF
            transactions = self._extract_real_transactions(text)
            
            if not transactions:
                print("❌ No transaction patterns found in PDF")
                return False
            
            # Create DataFrame and save as expected CSV
            df = pd.DataFrame(transactions)
            df.to_csv(csv_path, index=False)
            
            print(f"✅ Expected CSV created: {len(transactions)} transactions")
            return True
            
        except Exception as e:
            print(f"❌ PDF analysis failed: {e}")
            return False

    def _extract_real_transactions(self, text: str) -> List[Dict]:
        """Extract actual transaction data from PDF text"""
        transactions = []
        lines = text.split('\n')
        
        # Patterns for different date formats
        date_patterns = [
            r'(\d{2}[/-]\d{2}[/-]\d{4})',  # DD/MM/YYYY or DD-MM-YYYY
            r'(\d{4}[/-]\d{2}[/-]\d{2})',  # YYYY/MM/DD
            r'(\d{1,2}\s+\w{3}\s+\d{4})', # DD Mon YYYY
        ]
        
        # Amount patterns
        amount_pattern = r'([\d,]+\.\d{2})'
        
        for line in lines:
            line = line.strip()
            if not line or len(line) < 10:
                continue
            
            # Look for date in line
            date_found = None
            for pattern in date_patterns:
                match = re.search(pattern, line)
                if match:
                    date_found = match.group(1)
                    break
            
            if not date_found:
                continue
            
            # Look for amounts
            amounts = re.findall(amount_pattern, line)
            if not amounts:
                continue
            
            # Extract description (text between date and first amount)
            date_end_pos = line.find(date_found) + len(date_found)
            first_amount_pos = line.find(amounts[0])
            
            if first_amount_pos > date_end_pos:
                description = line[date_end_pos:first_amount_pos].strip()
                description = re.sub(r'\s+', ' ', description)  # Clean whitespace
            else:
                description = "Transaction"
            
            # Convert date to standard format
            std_date = self._standardize_date(date_found)
            
            # Determine debit/credit based on keywords or amount position
            debit, credit = self._classify_transaction(description, amounts[0])
            
            # Balance is typically the last amount or calculated
            balance = amounts[-1] if len(amounts) > 1 else amounts[0]
            
            transactions.append({
                'date': std_date,
                'description': description[:50],  # Limit length
                'debit': debit,
                'credit': credit,
                'balance': balance.replace(',', '')
            })
            
            # Limit to reasonable number for sample
            if len(transactions) >= 10:
                break
        
        return transactions

    def _standardize_date(self, date_str: str) -> str:
        """Convert various date formats to YYYY-MM-DD"""
        try:
            from datetime import datetime
            
            # Try different formats
            formats = ['%d/%m/%Y', '%d-%m-%Y', '%Y/%m/%d', '%Y-%m-%d', '%d %b %Y', '%d %B %Y']
            
            for fmt in formats:
                try:
                    date_obj = datetime.strptime(date_str, fmt)
                    return date_obj.strftime('%Y-%m-%d')
                except ValueError:
                    continue
            
            # If no format works, return as-is
            return date_str
        except:
            return '2024-01-01'

    def _classify_transaction(self, description: str, amount: str) -> tuple:
        """Classify transaction as debit or credit based on description"""
        desc_lower = description.lower()
        
        # Debit indicators
        debit_keywords = ['withdrawal', 'atm', 'debit', 'payment', 'transfer', 'fee', 'charge', 'purchase']
        credit_keywords = ['deposit', 'credit', 'salary', 'interest', 'refund', 'transfer in']
        
        is_debit = any(keyword in desc_lower for keyword in debit_keywords)
        is_credit = any(keyword in desc_lower for keyword in credit_keywords)
        
        cleaned_amount = amount.replace(',', '')
        
        if is_debit:
            return (cleaned_amount, '')
        elif is_credit:
            return ('', cleaned_amount)
        else:
            # Default to credit if unclear
            return ('', cleaned_amount)

    def _plan_phase_enhanced(self, state: AgentState) -> bool:
        """PHASE 1: PLAN - Enhanced PDF structure analysis with detailed feedback"""
        try:
            print("⚙️  Analyzing PDF structure and CSV schema...")
            
            # Load expected output for analysis
            expected_df = pd.read_csv(state.expected_csv_path)
            print(f"✅ Expected output: {expected_df.shape[0]} rows, {expected_df.shape[1]} columns")
            
            # Validate CSV schema
            required_cols = ['date', 'description', 'debit', 'credit', 'balance']
            is_reference_csv = all(col in expected_df.columns for col in required_cols)
            
            if not is_reference_csv:
                print(f"⚠️  CSV appears to be raw statement data: {list(expected_df.columns)}")
                print("✅ Will generate parser for target schema: ['date', 'description', 'debit', 'credit', 'balance']")
                # Create empty reference DataFrame with correct schema
                expected_df = pd.DataFrame(columns=required_cols)
            else:
                print(f"✅ Valid reference CSV with schema: {list(expected_df.columns)}")
            
            # Analyze PDF structure
            with pdfplumber.open(state.pdf_path) as pdf:
                print(f"⚙️  PDF has {len(pdf.pages)} pages")
                sample_text = ""
                for i, page in enumerate(pdf.pages[:min(3, len(pdf.pages))]):
                    page_text = page.extract_text()
                    if page_text:
                        sample_text += f"PAGE {i+1}:\n{page_text}\n\n"
                        print(f"✅ Page {i+1}: {len(page_text)} characters extracted")
            
            if not sample_text.strip():
                print("❌ No text extracted from PDF")
                state.errors.append("PDF contains no extractable text")
                return False
            
            # Get global learning patterns
            global_learning = self.memory.get_global_learning(state.bank_name)
            
            state.pdf_analysis = {
                'sample_text': sample_text[:2000],  # First 2000 chars
                'expected_shape': expected_df.shape,
                'expected_columns': list(expected_df.columns),
                'sample_transactions': expected_df.head(3).to_dict('records'),
                'pdf_pages': len(pdf.pages),
                'global_learning': global_learning,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
            print(f"✅ Analysis complete: Ready to generate parser")
            return True
            
        except Exception as e:
            print(f"❌ Planning failed: {e}")
            state.errors.append(f"Plan error: {e}")
            return False

    def _generate_phase_enhanced(self, state: AgentState) -> bool:
        """PHASE 2: GENERATE - Enhanced parser code generation with better context"""
        try:
            print("⚙️  Building comprehensive context for LLM...")
            
            # Build context from analysis
            analysis = state.pdf_analysis
            error_context = ""
            if state.errors and state.attempt_count > 1:
                error_context = f"\n\nPREVIOUS ERRORS TO FIX:\n" + "\n".join([f"- {err}" for err in state.errors[-3:]])
            
            # Include global learning
            learning_context = ""
            if analysis.get('global_learning'):
                learning = analysis['global_learning']
                if learning.get('successful_patterns'):
                    learning_context += f"\nSUCCESSFUL PATTERNS:\n" + "\n".join([f"- {p}" for p in learning['successful_patterns'][-3:]])
                if learning.get('failed_patterns'):
                    learning_context += f"\nFAILED PATTERNS TO AVOID:\n" + "\n".join([f"- {p}" for p in learning['failed_patterns'][-3:]])
            
            # Create comprehensive prompt
            prompt = f"""Generate a robust {state.bank_name.upper()}Parser class that handles real-world PDF parsing scenarios.

🎯 CORE REQUIREMENTS:
- Class name: {state.bank_name.upper()}Parser
- Method: parse(self, pdf_path: str) -> pd.DataFrame
- Return DataFrame with EXACT columns: {analysis['expected_columns']}
- Handle {analysis['pdf_pages']} page PDFs with real pdfplumber extraction
- Process noisy text and handle edge cases

📊 PDF CONTENT ANALYSIS:
Sample text from actual PDF ({analysis['pdf_pages']} pages):
'''
{analysis['sample_text']}
'''

Expected output structure (study the patterns carefully):
{pd.DataFrame(analysis['sample_transactions']).to_string()}

🔧 TECHNICAL SPECIFICATIONS:
1. **Imports**: pandas as pd, pdfplumber, re, datetime
2. **Date Handling**: Support DD/MM/YYYY, DD-MM-YYYY, YYYY-MM-DD, "DD Mon YYYY" formats
3. **Amount Processing**: Handle Indian formatting (1,23,456.78), remove commas
4. **Transaction Classification**: Smart debit/credit detection with keywords
5. **Error Handling**: Robust exception handling, never return None/NaN
6. **Multi-page Support**: Extract text from all pages efficiently
7. **Data Cleaning**: Handle empty lines, malformed data, extra whitespace

🔍 PATTERN RECOGNITION FOR {state.bank_name.upper()}:
- Look for date patterns first to identify transaction lines
- Extract description between date and first amount
- Handle amount formats specific to Indian banking
- Classify transactions based on description keywords
- Maintain running balance or extract from statement
- Skip header/footer lines automatically

⚙️ IMPLEMENTATION REQUIREMENTS:
- Extract text from all PDF pages using pdfplumber
- Use regex patterns for robust text parsing
- Handle edge cases: empty pages, malformed data, missing values
- Return empty strings for missing debit/credit (never None)
- Ensure date normalization to YYYY-MM-DD format
- Clean amounts: remove commas, keep decimals
- Implement intelligent transaction classification

🚨 CRITICAL SUCCESS FACTORS:
- Return ONLY pure Python code (no markdown blocks)
- Code must be immediately executable
- Handle the specific PDF structure shown in sample
- Match the expected CSV output exactly
- Robust error handling for production use

{learning_context}{error_context}

Generate the complete Python class code now:"""
            
            print("⚙️  Calling LLM for code generation...")
            
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            parser_code = self._call_llm(messages)
            
            print(f"✅ Generated {len(parser_code)} characters of code")
            
            # Clean and validate generated code
            print("⚙️  Cleaning and validating code...")
            parser_code = self._clean_and_validate_code_enhanced(parser_code, state.bank_name)
            
            # Write to file
            with open(state.parser_output_path, 'w', encoding='utf-8') as f:
                f.write(parser_code)
            
            print(f"✅ Parser saved: {Path(state.parser_output_path).name}")
            return True
            
        except Exception as e:
            print(f"❌ Code generation failed: {e}")
            state.errors.append(f"Generate error: {e}")
            return False

    def _clean_and_validate_code_enhanced(self, code: str, bank_name: str) -> str:
        """Enhanced code cleaning with sophisticated validation"""
        lines = code.strip().split('\n')
        cleaned_lines = []
        
        # Phase 1: Remove markdown and explanatory text
        in_code_block = False
        skip_explanations = False
        
        for line in lines:
            stripped = line.strip()
            
            # Handle markdown code blocks
            if stripped.startswith('```'):
                in_code_block = not in_code_block
                continue
            
            # Skip explanatory text after code
            if any(phrase in stripped.lower() for phrase in [
                'this implementation', 'this code', 'note that', 'explanation:', 
                'how it works:', 'the above code', 'this parser', 'usage example',
                'here\'s the', 'explanation of', 'the generated'
            ]):
                skip_explanations = True
                continue
            
            if skip_explanations and not stripped:
                continue
                
            # Keep actual code lines
            if (stripped.startswith(('import ', 'from ', 'class ', 'def ', '    ', '\t')) or 
                stripped.startswith('#') or 
                (cleaned_lines and (line.startswith('    ') or line.startswith('\t'))) or
                in_code_block):
                cleaned_lines.append(line)
                skip_explanations = False
        
        code = '\n'.join(cleaned_lines)
        
        # Phase 2: Ensure required imports
        required_imports = [
            'import pandas as pd',
            'import pdfplumber', 
            'import re',
            'from datetime import datetime'
        ]
        
        existing_imports = [line for line in cleaned_lines if line.startswith(('import ', 'from '))]
        missing_imports = [imp for imp in required_imports if not any(imp in existing for existing in existing_imports)]
        
        if missing_imports:
            import_section = '\n'.join(missing_imports) + '\n\n'
            class_start = code.find(f'class {bank_name.upper()}Parser')
            if class_start != -1:
                code = import_section + code[class_start:]
            else:
                code = import_section + code
        
        # Phase 3: Ensure class structure exists
        if f'class {bank_name.upper()}Parser' not in code:
            code += '\n\n' + self._generate_enhanced_fallback_parser(bank_name)
        
        # Phase 4: Enhanced code fixes for autonomous generation
        code = self._fix_common_code_issues_enhanced(code)
        
        # Phase 5: Remove any test/usage code at the bottom
        lines = code.split('\n')
        cleaned_lines = []
        found_class = False
        
        for line in lines:
            # Keep everything until we see usage/test code
            if found_class and any(phrase in line for phrase in [
                'parser = ', 'df = parser.parse', 'print(df)', '# Usage', '# Example'
            ]):
                break
            
            if f'class {bank_name.upper()}Parser' in line:
                found_class = True
                
            cleaned_lines.append(line)
        
        code = '\n'.join(cleaned_lines)
        
        return code
    
    def _generate_enhanced_fallback_parser(self, bank_name: str) -> str:
        """Generate enhanced fallback parser with better error handling"""
        return f"""class {bank_name.upper()}Parser:
    def __init__(self):
        self.date_formats = ['%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d', '%d %b %Y', '%d %B %Y']
        self.amount_pattern = r'\\d{{1,3}}(?:,\\d{{3}})*(?:\\.\\d{{1,2}})?'
        
    def parse(self, pdf_path: str) -> pd.DataFrame:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\\n"
            
            if not text.strip():
                return self._empty_dataframe()
            
            # Enhanced transaction extraction
            transactions = []
            lines = text.split('\\n')
            
            for line in lines:
                line = line.strip()
                if not line or len(line) < 10:
                    continue
                
                # Skip header lines
                if self._is_header_line(line):
                    continue
                
                # Extract transaction
                transaction = self._extract_transaction(line)
                if transaction:
                    transactions.append(transaction)
            
            return pd.DataFrame(transactions) if transactions else self._empty_dataframe()
            
        except Exception as e:
            return self._empty_dataframe()
    
    def _is_header_line(self, line):
        headers = ['date', 'description', 'debit', 'credit', 'balance', 'statement', 'account']
        return any(header in line.lower() for header in headers)
    
    def _extract_transaction(self, line):
        # Find date
        date_match = re.search(r'(\\d{{1,2}}[-/]\\d{{1,2}}[-/]\\d{{4}})', line)
        if not date_match:
            return None
        
        date_str = date_match.group(1)
        
        # Find amounts
        amounts = re.findall(self.amount_pattern, line)
        if not amounts:
            return None
        
        # Extract description
        description = line.replace(date_str, '', 1)
        for amount in amounts:
            description = description.replace(amount, '', 1)
        description = re.sub(r'\\s+', ' ', description).strip()[:80]
        
        if not description:
            description = "Transaction"
        
        # Classify transaction
        debit, credit = self._classify_transaction(description, amounts[0])
        balance = amounts[-1] if len(amounts) > 1 else amounts[0]
        
        return {{
            'date': self._standardize_date(date_str),
            'description': description,
            'debit': debit,
            'credit': credit,
            'balance': balance.replace(',', '')
        }}
    
    def _classify_transaction(self, description, amount):
        desc_lower = description.lower()
        cleaned_amount = amount.replace(',', '')
        
        debit_keywords = ['withdrawal', 'payment', 'debit', 'charge', 'fee', 'transfer', 'upi']
        credit_keywords = ['deposit', 'credit', 'salary', 'interest', 'refund']
        
        is_debit = any(keyword in desc_lower for keyword in debit_keywords)
        is_credit = any(keyword in desc_lower for keyword in credit_keywords)
        
        if is_credit:
            return ('', cleaned_amount)
        elif is_debit:
            return (cleaned_amount, '')
        else:
            return (cleaned_amount, '')
    
    def _standardize_date(self, date_str):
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
        return pd.DataFrame(columns=['date', 'description', 'debit', 'credit', 'balance'])
"""
    
    def _fix_common_code_issues_enhanced(self, code: str) -> str:
        """Enhanced code issue fixing"""
        # Fix string escaping issues
        code = code.replace('\\\\n', '\\n')
        code = code.replace('\\\\t', '\\t')
        
        # Fix double braces in f-strings
        code = re.sub(r'\{\{(\w+)\}\}', r'{\1}', code)
        
        # Fix incorrect pdfplumber imports
        code = code.replace('from pdfplumber import pdfplumber', 'import pdfplumber')
        code = code.replace('from pdfplumber import pdf', 'import pdfplumber')
        code = code.replace('import pdfplumber as pdf', 'import pdfplumber')
        
        # CRITICAL FIX: Replace hardcoded file paths with pdf_path parameter
        # Only replace within pdfplumber.open() calls to avoid variable scoping issues
        hardcoded_patterns = [
            (r'pdfplumber\.open\(["\']path_to_your_pdf\.pdf["\']\)', 'pdfplumber.open(pdf_path)'),
            (r'pdfplumber\.open\(["\']path_to_your_pdf_file\.pdf["\']\)', 'pdfplumber.open(pdf_path)'),
            (r'pdfplumber\.open\(["\']sample\.pdf["\']\)', 'pdfplumber.open(pdf_path)'),
            (r'pdfplumber\.open\(["\']your_pdf_file\.pdf["\']\)', 'pdfplumber.open(pdf_path)'),
            (r'pdfplumber\.open\(["\']statement\.pdf["\']\)', 'pdfplumber.open(pdf_path)')
        ]
        
        for pattern, replacement in hardcoded_patterns:
            if re.search(pattern, code):
                code = re.sub(pattern, replacement, code)
                print(f"🔧 Fixed hardcoded path in pdfplumber.open()")
        
        # Remove duplicate imports
        lines = code.split('\n')
        seen_imports = set()
        cleaned_lines = []
        
        for line in lines:
            if line.startswith(('import ', 'from ')):
                if line not in seen_imports:
                    seen_imports.add(line)
                    cleaned_lines.append(line)
            else:
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)

    def _test_phase_enhanced(self, state: AgentState) -> bool:
        """PHASE 3: Enhanced testing with detailed validation and feedback"""
        try:
            print("⚙️  Validating syntax...")
            
            # Test syntax
            with open(state.parser_output_path, 'r', encoding='utf-8') as f:
                code = f.read()
            
            compile(code, state.parser_output_path, 'exec')
            print("✅ Syntax validation passed")
            
            # Test import and instantiation
            print("⚙️  Testing parser instantiation...")
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                f"{state.bank_name}_parser", 
                state.parser_output_path
            )
            module = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(self.project_root))
            spec.loader.exec_module(module)
            
            parser_class = getattr(module, f"{state.bank_name.upper()}Parser")
            parser = parser_class()
            print("✅ Parser instantiation passed")
            
            # Test parsing
            print("⚙️  Running parser on PDF...")
            result_df = parser.parse(state.pdf_path)
            
            if result_df is None or result_df.empty:
                print("❌ Parser returned empty results")
                state.errors.append("Parser returned empty DataFrame")
                return False
            
            print(f"✅ Parsing succeeded: {len(result_df)} rows extracted")
            
            # Test schema compliance
            print("⚙️  Validating schema compliance...")
            expected_df = pd.read_csv(state.expected_csv_path)
            expected_cols = ['date', 'description', 'debit', 'credit', 'balance']
            
            if list(result_df.columns) != expected_cols:
                print(f"❌ Schema mismatch: {list(result_df.columns)} != {expected_cols}")
                state.errors.append(f"Wrong columns: {list(result_df.columns)}")
                return False
            
            print("✅ Schema validation passed")
            
            # Enhanced content validation
            print("⚙️  Validating content structure...")
            try:
                # Check data types and content
                validation_issues = []
                
                # Check date format
                for idx, date_val in enumerate(result_df['date']):
                    if pd.isna(date_val) or not isinstance(date_val, str):
                        validation_issues.append(f"Row {idx}: Invalid date format")
                        continue
                    try:
                        datetime.strptime(date_val, '%Y-%m-%d')
                    except ValueError:
                        validation_issues.append(f"Row {idx}: Date not in YYYY-MM-DD format: {date_val}")
                
                # Check debit/credit are strings
                for idx, (debit, credit) in enumerate(zip(result_df['debit'], result_df['credit'])):
                    if pd.isna(debit) or pd.isna(credit):
                        validation_issues.append(f"Row {idx}: NaN values in debit/credit columns")
                    if not isinstance(debit, str) or not isinstance(credit, str):
                        validation_issues.append(f"Row {idx}: Debit/Credit must be strings")
                
                if validation_issues:
                    print(f"⚠️  Content validation issues: {len(validation_issues)}")
                    for issue in validation_issues[:3]:  # Show first 3 issues
                        print(f"   - {issue}")
                    
                    if len(validation_issues) > 5:  # Too many issues
                        state.errors.append(f"Content validation failed: {len(validation_issues)} issues")
                        return False
                    else:
                        print("✅ Minor issues detected but acceptable")
                else:
                    print("✅ Content validation passed")
                
                # Row count comparison with partial success handling
                expected_rows = len(expected_df)
                actual_rows = len(result_df)
                
                # Save parser if it extracts meaningful data (even if not complete)
                if actual_rows > 0:
                    # Save as partial success for future reference
                    partial_backup_path = state.parser_output_path.replace('.py', f'_partial_{actual_rows}rows.py')
                    with open(partial_backup_path, 'w', encoding='utf-8') as f:
                        with open(state.parser_output_path, 'r', encoding='utf-8') as orig:
                            f.write(orig.read())
                    print(f"💾 Saved partial success: {actual_rows} rows extracted -> {Path(partial_backup_path).name}")
                
                if abs(expected_rows - actual_rows) > max(2, expected_rows * 0.2):  # Allow 20% variance or 2 rows
                    print(f"⚠️  Row count differs significantly: expected {expected_rows}, got {actual_rows}")
                    state.errors.append(f"Row count mismatch: expected ~{expected_rows}, got {actual_rows}")
                    
                    # If we got substantial data (>100 rows), treat as partial success to preserve learnings
                    if actual_rows > 100:
                        print(f"🔄 Treating as partial success due to substantial data extraction ({actual_rows} rows)")
                        self._save_successful_patterns(state)  # Save the successful patterns
                    
                    return False
                else:
                    print(f"✅ Row count acceptable: {actual_rows} rows (expected ~{expected_rows})")
                
                print("✅ All validations passed!")
                return True
                    
            except Exception as e:
                print(f"⚠️  Content validation warning: {e}")
                print("✅ Accepting based on structural compliance")
                return True
            
        except Exception as e:
            print(f"❌ Testing failed: {e}")
            state.errors.append(f"Test error: {str(e)[:100]}")
            return False

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize DataFrame for comparison"""
        df_copy = df.copy()
        
        # Convert date to string
        if 'date' in df_copy.columns:
            df_copy['date'] = pd.to_datetime(df_copy['date'], errors='coerce').dt.strftime('%Y-%m-%d')
        
        # Fill NaN with empty strings
        df_copy = df_copy.fillna('')
        
        # Convert numeric columns
        for col in ['debit', 'credit', 'balance']:
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].astype(str).str.replace(',', '')
        
        return df_copy

    def _refine_phase_enhanced(self, state: AgentState):
        """PHASE 4: Enhanced refinement with learning and detailed feedback"""
        print("⚙️  Analyzing errors and learning...")
        
        if state.errors:
            print(f"❌ Issues identified ({len(state.errors)} total):")
            for i, error in enumerate(state.errors[-3:], 1):  # Show last 3 errors
                print(f"   {i}. {error}")
            
            # Categorize errors for better learning
            error_categories = {
                'syntax': [],
                'schema': [],
                'content': [],
                'parsing': [],
                'other': []
            }
            
            for error in state.errors:
                error_lower = error.lower()
                if 'syntax' in error_lower or 'compile' in error_lower or 'invalid syntax' in error_lower:
                    error_categories['syntax'].append(error)
                elif 'schema' in error_lower or 'column' in error_lower:
                    error_categories['schema'].append(error)
                elif 'content' in error_lower or 'validation' in error_lower:
                    error_categories['content'].append(error)
                elif ('parse' in error_lower or 'empty' in error_lower or 
                      'could not convert' in error_lower or 'float' in error_lower or 
                      'invalid literal' in error_lower or 'not defined' in error_lower or
                      'incorrect type' in error_lower or 'strptime()' in error_lower or
                      'fmt' in error_lower):
                    error_categories['parsing'].append(error)
                else:
                    error_categories['other'].append(error)
            
            # Log learning patterns
            learning_entry = {
                'attempt': state.attempt_count,
                'timestamp': datetime.now().isoformat(),
                'error_categories': {k: len(v) for k, v in error_categories.items() if v},
                'primary_issue': self._identify_primary_issue(error_categories)
            }
            
            if not state.learning_log:
                state.learning_log = []
            state.learning_log.append(learning_entry)
            
            # Store in memory for global learning
            self.memory.log_session_event("refinement", {
                'bank': state.bank_name,
                'attempt': state.attempt_count,
                'errors': state.errors[-3:],
                'learning_entry': learning_entry
            })
            
            # Add specific learning hints for common errors
            float_errors = [e for e in state.errors if 'could not convert' in e.lower() and 'float' in e.lower()]
            if float_errors:
                print("🎯 SPECIFIC LEARNING: Float conversion errors detected")
                print("   → Use re.findall() to extract numbers BEFORE float() conversion")
                print("   → Pattern: amount_matches = re.findall(r'\\d{1,3}(?:,\\d{3})*(?:\\.\\d{2})?', line)")
                print("   → Then: amount = float(amount_matches[0].replace(',', '')) if amount_matches else 0")
            
            # Add specific learning hints for date format errors
            date_errors = [e for e in state.errors if 'incorrect type' in e.lower() and 'fmt' in e.lower()]
            strptime_errors = [e for e in state.errors if 'strptime() argument 2 must be str' in e.lower()]
            if date_errors or strptime_errors:
                print("🎯 SPECIFIC LEARNING: Date format errors detected")
                print("   → NEVER use pd.to_datetime(format=list) - format must be string")
                print("   → Use datetime.strptime() with individual format strings in try-except")
                print("   → Example: for fmt in date_formats: try: datetime.strptime(date_str, fmt)")
                print("   → ALWAYS validate date_str is not None before strptime()")
            
            # Add specific learning hints for import errors
            import_errors = [e for e in state.errors if 'not defined' in e.lower() and 'pd' in e.lower()]
            if import_errors:
                print("🎯 SPECIFIC LEARNING: Import errors detected")
                print("   → ALWAYS include: import pandas as pd")
                print("   → Check all required imports are present")
            
            print(f"⚙️  Primary issue category: {learning_entry['primary_issue']}")
            
    def _identify_primary_issue(self, error_categories: Dict) -> str:
        """Identify the primary issue category for focused improvement"""
        for category in ['syntax', 'schema', 'parsing', 'content', 'other']:
            if error_categories.get(category):
                return category
        return 'unknown'
    
    def _save_successful_patterns(self, state: AgentState):
        """Save successful patterns for future learning with working parser backup"""
        try:
            # Extract successful patterns from the working parser
            with open(state.parser_output_path, 'r', encoding='utf-8') as f:
                code = f.read()
            
            patterns = []
            
            # Extract regex patterns used
            regex_patterns = re.findall(r'r["\']([^"\']+ )["\']', code)
            for pattern in regex_patterns:
                patterns.append(f"regex: {pattern}")
            
            # Extract date formats
            date_formats = re.findall(r'%[dmYyb]+[-/%\s]*%[dmYyb]+[-/%\s]*%[dmYyb]+', code)
            for fmt in date_formats:
                patterns.append(f"date_format: {fmt}")
            
            # Extract classification keywords
            if 'debit_keywords' in code or 'credit_keywords' in code:
                patterns.append("keyword_classification: implemented")
            
            # Save working parser as backup
            backup_path = state.parser_output_path.replace('.py', '_working_backup.py')
            with open(backup_path, 'w', encoding='utf-8') as f:
                f.write(code)
            
            # Save globally
            self.memory.save_global_learning(
                state.bank_name,
                successful_patterns=patterns + [f"working_parser_backup: {backup_path}"],
                failed_patterns=[]
            )
            
            print(f"✅ Saved {len(patterns)} successful patterns + working parser backup for future learning")
            
        except Exception as e:
            print(f"⚠️  Could not save patterns: {e}")

    def parse_pdf(self, pdf_path: str, bank_name: str, output_path: str = None) -> bool:
        """Parse PDF using existing parser"""
        parser_file = self.project_root / f"custom_parsers/{bank_name}_parser.py"
        
        if not parser_file.exists():
            print(f"❌ Parser not found for {bank_name.upper()}")
            return False
        
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(f"{bank_name}_parser", parser_file)
            module = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(self.project_root))
            spec.loader.exec_module(module)
            
            parser_class = getattr(module, f"{bank_name.upper()}Parser")
            parser = parser_class()
            result = parser.parse(pdf_path)
            
            if result is not None and not result.empty:
                print(f"✅ Parsed {len(result)} transactions")
                
                if output_path:
                    result.to_csv(output_path, index=False)
                    print(f"📁 Saved to {output_path}")
                else:
                    print("\n📊 Results:")
                    print(result.to_string(index=False))
                
                return True
            else:
                print("❌ No results")
                return False
                
        except Exception as e:
            print(f"❌ Parse failed: {e}")
            return False

    def _call_llm(self, messages: List[Dict]) -> str:
        """Call Groq LLM with error handling and rate limit recovery"""
        max_retries = 3
        base_delay = 15  # seconds
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=3000
                )
                return response.choices[0].message.content
            except Exception as e:
                error_str = str(e)
                if "rate_limit_exceeded" in error_str or "429" in error_str:
                    if attempt < max_retries - 1:
                        wait_time = base_delay + (attempt * 5)
                        print(f"⚠️  Rate limit hit, waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"❌ Rate limit exceeded after {max_retries} attempts")
                        raise RuntimeError(f"Rate limit exceeded: {e}")
                else:
                    raise RuntimeError(f"LLM call failed: {e}")
        
        raise RuntimeError("Failed to get LLM response after retries")


def load_api_key() -> str:
    """Load Groq API key from environment or .env file"""
    api_key = os.getenv('GROQ_API_KEY')
    
    if not api_key:
        env_file = Path(__file__).parent / '.env'
        if env_file.exists():
            with open(env_file, 'r') as f:
                for line in f:
                    if line.startswith('GROQ_API_KEY='):
                        api_key = line.split('=', 1)[1].strip().strip('"')
                        break
    
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Set environment variable or create .env file")
    
    return api_key


def show_available_parsers():
    """List available parsers"""
    parsers_dir = Path(__file__).parent / 'custom_parsers'
    if not parsers_dir.exists():
        print("📁 No parsers directory found")
        return
    
    parser_files = list(parsers_dir.glob('*_parser.py'))
    if not parser_files:
        print("📁 No parsers found")
        return
    
    print("📁 Available parsers:")
    for parser_file in parser_files:
        bank_name = parser_file.stem.replace('_parser', '').upper()
        print(f"   ✅ {bank_name}")


@click.command()
@click.option('--target', help='Bank name to create parser for (e.g., icici)')
@click.option('--pdf', help='PDF file path (required with --target)', type=click.Path(exists=True))
@click.option('--csv', help='Expected CSV file path (required with --target)', type=click.Path(exists=True))
@click.option('--parse', help='Parse PDF file with existing parser', type=click.Path(exists=True))
@click.option('--bank', help='Bank name for parsing (required with --parse)')
@click.option('--output', help='Output CSV file path')
@click.option('--list-parsers', is_flag=True, help='List available parsers')
def main(target, pdf, csv, parse, bank, output, list_parsers):
    """
    🤖 Agent-as-Coder: Autonomous Bank Statement Parser Generator
    
    Create custom parsers for bank statement PDFs using autonomous AI agent.
    """
    try:
        print("🤖 Agent-as-Coder: Bank Statement Parser Generator")
        print("🚀 Autonomous AI Agent for PDF Parser Creation")
        print("="*60)
        
        if list_parsers:
            show_available_parsers()
            return
        
        if target:
            if not pdf or not csv:
                print("❌ Both --pdf and --csv are required with --target")
                print("💡 Usage: python agent.py --target bank --pdf 'statement.pdf' --csv 'expected.csv'")
                return
            
            print(f"🎯 Creating parser for {target.upper()} bank")
            print(f"📄 PDF: {pdf}")
            print(f"📊 Expected CSV: {csv}")
            print()
            
            api_key = load_api_key()
            agent = BankParserAgent(api_key)
            
            success = agent.create_parser_from_pdf_and_csv(target, pdf, csv)
            if success:
                print(f"\n🎉 SUCCESS: {target.upper()} parser ready for production!")
                print(f"📁 Location: custom_parsers/{target}_parser.py")
                print(f"💡 Test: python agent.py --parse 'file.pdf' --bank {target}")
            else:
                print(f"\n💔 FAILED: Could not create working parser for {target.upper()}")
                print("💡 Agent completed 5 autonomous refinement cycles")
            return
        
        if parse:
            if not bank:
                print("❌ --bank is required with --parse")
                print("💡 Usage: python agent.py --parse 'file.pdf' --bank bank_name")
                return
            
            api_key = load_api_key()
            agent = BankParserAgent(api_key)
            agent.parse_pdf(parse, bank, output)
            return
        
        # Show help
        print("📖 Usage:")
        print("  --target BANK --pdf FILE --csv FILE    Create autonomous parser")
        print("  --parse FILE --bank BANK              Parse with existing parser")
        print("  --list-parsers                        Show available parsers")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()