#!/usr/bin/env python3

try:
    from agent import load_api_key, BankParserAgent
    
    print("Loading API key...")
    api_key = load_api_key()
    print(f"API key loaded: {api_key[:10]}...")
    
    print("Initializing agent...")
    agent = BankParserAgent(api_key)
    
    print("Starting parser creation...")
    result = agent.create_parser_from_pdf_and_csv('karnataka', 'karnataka_sample.pdf', 'karnataka_sample.csv')
    print(f"Final result: {result}")
    
except Exception as e:
    import traceback
    print(f"Error occurred: {e}")
    print("Full traceback:")
    traceback.print_exc()