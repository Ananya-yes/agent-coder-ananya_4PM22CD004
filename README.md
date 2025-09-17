# 🤖 Agent-as-Coder: Bank Statement Parser Generator

An intelligent coding agent that generates custom parsers for bank statement PDFs using true agent paradigm (plan → call tools → observe → refine).

## 🚀 5-Step Setup & Usage

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Set API Key
Create a `.env` file in project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

### Step 3: Prepare Your Data
You need both a PDF and the expected CSV output:
- **PDF**: Bank statement PDF file
- **CSV**: Expected output with columns: `['date', 'description', 'debit', 'credit', 'balance']`

### Step 4: Generate Parser (Enhanced Autonomous Agent)
```bash
python agent.py --target icici --pdf "statement.pdf" --csv "expected.csv"
```

### Step 5: Parse PDFs
```bash
python agent.py --parse "new_statement.pdf" --bank icici --output "results.csv"
```

## 🧠 Enhanced Agent Architecture

The agent now features **enhanced autonomy** with session memory and extended learning:

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐
│    PLAN     │ -> │ CALL TOOLS   │ -> │   OBSERVE   │ -> │   REFINE    │
│             │    │              │    │             │    │             │
│ • Analyze   │    │ • Generate   │    │ • Test      │    │ • Learn     │
│   PDF+CSV   │    │   Code       │    │   Parser    │    │   from      │
│ • Validate  │    │ • Write      │    │ • Validate  │    │   Errors    │
│   Schema    │    │   to File    │    │   Output    │    │ • Improve   │
│ • Load      │    │ • Run Tests  │    │ • Compare   │    │   Next      │
│   Memory    │    │              │    │   Results   │    │   Cycle     │
└─────────────┘    └──────────────┘    └─────────────┘    └─────────────┘
                                                                   │
                                                                   │
                   ┌─────────────────────────────────────────────┘
                   │
                   ▼
              ┌─────────────┐
              │   MEMORY    │
              │             │
              │ • Session   │
              │   Tracking  │
              │ • Global    │
              │   Learning  │
              │ • Pattern   │
              │   Storage   │
              └─────────────┘
```

**New Features:**
- ✅ **Extended Retry Logic**: Up to 5 attempts (was 3)
- ✅ **Session Memory**: Tracks conversation and learning
- ✅ **Real-time Feedback**: Detailed CLI progress updates
- ✅ **Enhanced Validation**: Better content and schema checking
- ✅ **Global Learning**: Stores successful patterns across sessions
- ✅ **Smart Error Classification**: Categorizes and learns from failures

## 📊 Parser Contract

All generated parsers implement:
```python
def parse(pdf_path: str) -> pd.DataFrame:
    # Returns DataFrame with columns: ['date', 'description', 'debit', 'credit', 'balance']
```

## 💡 Additional Commands

```bash
# List available parsers
python agent.py --list-parsers

# Create parser for different banks
python agent.py --target sbi --pdf "sbi_statement.pdf" --csv "sbi_expected.csv"
python agent.py --target hdfc --pdf "hdfc_statement.pdf" --csv "hdfc_expected.csv"

# Parse without saving to file
python agent.py --parse "statement.pdf" --bank icici
```

## 🎯 Core Features

- ✅ **T1**: Enhanced agent loop with plan → generate → test → self-fix (≤5 attempts)
- ✅ **T2**: CLI command creates custom parser from PDF & CSV samples  
- ✅ **T3**: Parser contract returns standardized DataFrame
- ✅ **T4**: Automated testing with enhanced validation
- ✅ **T5**: Complete documentation with enhanced agent architecture
- ✅ **NEW**: Session memory and global learning system
- ✅ **NEW**: Real-time progress feedback and error categorization
- ✅ **NEW**: Extended retry logic with intelligent refinement

The agent generates **human-like code** with natural variable names, thoughtful comments, and robust error handling - designed for production banking systems.