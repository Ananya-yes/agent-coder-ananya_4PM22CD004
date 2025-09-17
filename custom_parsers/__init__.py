"""
Custom Parsers Package

This package contains bank-specific parsers that inherit from BaseBankParser.
Each parser implements the parse() method to extract transaction data from
bank statement PDFs and return it in a standardized DataFrame format.
"""

# Import available parsers
try:
    from .icici_parser import ICICIParser
except ImportError:
    pass

try:
    from .hdfc_parser import HDFCParser
except ImportError:
    pass

try:
    from .kbank_parser import KBANKParser
except ImportError:
    pass

__all__ = []

# Custom bank statement parsers
