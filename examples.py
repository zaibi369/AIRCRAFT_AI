#!/usr/bin/env python3
"""
Quick Example Scripts - Copy & Run These
"""

# ============================================================================
# EXAMPLE 1: File Organization with Code Generation
# ============================================================================

def example1_organize_files():
    """AI generates code to organize files by type"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 1: Organize Downloads folder")
    print("=" * 60)
    
    make_code("""
    Organize files in /tmp/test_files into subfolders by extension.
    Create folders like /tmp/test_files/Images, /tmp/test_files/Documents, etc.
    Show summary of what was moved.
    """)


# ============================================================================
# EXAMPLE 2: System Information Gathering
# ============================================================================

def example2_system_info():
    """Gather and display system information"""
    from ollama_automation import chat_with_ai
    
    print("\n🎯 Example 2: System Information")
    print("=" * 60)
    
    requests_list = [
        "what's my current disk usage?",
        "how much RAM do I have total?",
        "what's my system information?",
    ]
    
    for request in requests_list:
        print(f"\n📌 Request: {request}")
        response, result = chat_with_ai(request, use_tools=True)
        if result:
            print(f"Result: {result[:500]}")


# ============================================================================
# EXAMPLE 3: File Search and Analysis
# ============================================================================

def example3_search_files():
    """Search for files and analyze them"""
    from ollama_automation import chat_with_ai
    
    print("\n🎯 Example 3: File Search & Analysis")
    print("=" * 60)
    
    response, result = chat_with_ai(
        "find all .py files in my home directory and count them",
        use_tools=True
    )
    print(f"AI Response: {response}")
    print(f"Result: {result}")


# ============================================================================
# EXAMPLE 4: Code Generation - Data Processing
# ============================================================================

def example4_data_processing():
    """Generate code for data processing"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 4: Data Processing")
    print("=" * 60)
    
    make_code("""
    Create a sample dataset with 100 random numbers (1-1000).
    Calculate and print:
    - Mean
    - Median
    - Standard Deviation
    - Min and Max
    - Sort them and show top 5
    """)


# ============================================================================
# EXAMPLE 5: Code Generation - File Creation
# ============================================================================

def example5_generate_files():
    """Generate code that creates multiple files"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 5: Generate Multiple Files")
    print("=" * 60)
    
    make_code("""
    Create 5 text files in /tmp:
    - file1.txt with "Hello"
    - file2.txt with "World"
    - file3.txt with numbers 1-10
    - file4.txt with random data
    - file5.txt with your name
    
    Then list them all.
    """)


# ============================================================================
# EXAMPLE 6: Code Generation - String/Text Processing
# ============================================================================

def example6_text_processing():
    """Generate code for text processing"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 6: Text Processing")
    print("=" * 60)
    
    make_code("""
    Given text: "the quick brown fox jumps over the lazy dog"
    
    Do this:
    1. Count vowels and consonants
    2. Find most common letter
    3. Reverse the string
    4. Convert to uppercase and lowercase
    5. Count words
    """)


# ============================================================================
# EXAMPLE 7: Code Generation - Mathematical Operations
# ============================================================================

def example7_math_operations():
    """Generate code for mathematical calculations"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 7: Math Operations")
    print("=" * 60)
    
    make_code("""
    Generate a multiplication table for numbers 1-10.
    Also calculate:
    - Fibonacci sequence (first 15 numbers)
    - Prime numbers up to 50
    - Factorial of 10
    """)


# ============================================================================
# EXAMPLE 8: Code Generation - List/Dict Manipulation
# ============================================================================

def example8_list_operations():
    """Generate code for list and dictionary operations"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 8: List & Dictionary Operations")
    print("=" * 60)
    
    make_code("""
    Create a list of 10 random numbers.
    Then:
    1. Remove duplicates
    2. Sort in ascending order
    3. Find numbers greater than 50
    4. Create a dictionary with number as key and square as value
    5. Find the average
    """)


# ============================================================================
# EXAMPLE 9: Code Generation - JSON Handling
# ============================================================================

def example9_json_operations():
    """Generate code for JSON processing"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 9: JSON Processing")
    print("=" * 60)
    
    make_code("""
    Create a sample JSON with user data:
    {
        "users": [
            {"name": "Alice", "age": 30, "city": "NYC"},
            {"name": "Bob", "age": 25, "city": "LA"},
            {"name": "Charlie", "age": 35, "city": "Chicago"}
        ]
    }
    
    Then:
    1. Parse the JSON
    2. Get all user names
    3. Find users older than 26
    4. Pretty print it
    """)


# ============================================================================
# EXAMPLE 10: Interactive Mode
# ============================================================================

def example10_interactive():
    """Run interactive mode - you give commands, AI executes"""
    from ollama_automation import interactive_mode
    
    print("\n🎯 Example 10: Interactive Mode")
    print("=" * 60)
    print("Starting interactive mode. You can ask anything!")
    print("Examples:")
    print('  - "list files in /tmp"')
    print('  - "create a file called test.txt with hello world"')
    print('  - "generate code to calculate fibonacci"')
    print('  - Type "exit" to quit\n')
    
    interactive_mode()


# ============================================================================
# EXAMPLE 11: Chained Commands
# ============================================================================

def example11_chained_commands():
    """Multiple commands executed in sequence"""
    from ollama_automation import chat_with_ai, make_code
    
    print("\n🎯 Example 11: Chained Commands")
    print("=" * 60)
    
    # Step 1: Create a file
    print("\n📌 Step 1: Create a test file")
    chat_with_ai("create a file called mydata.txt with some sample data", use_tools=True)
    
    # Step 2: List files
    print("\n📌 Step 2: List files in current directory")
    response, result = chat_with_ai("show me the files", use_tools=True)
    
    # Step 3: Generate code to process it
    print("\n📌 Step 3: Generate code to process data")
    make_code("Read mydata.txt and count lines and characters")


# ============================================================================
# EXAMPLE 12: Code Generation - Error Handling
# ============================================================================

def example12_error_handling():
    """Generate code with proper error handling"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 12: Error Handling")
    print("=" * 60)
    
    make_code("""
    Write code that:
    1. Tries to open a file that might not exist (/tmp/nonexistent.txt)
    2. Catches the error properly
    3. Shows a friendly error message
    4. Creates the file if it doesn't exist
    5. Writes sample data to it
    """)


# ============================================================================
# EXAMPLE 13: Code Generation - Working with Directories
# ============================================================================

def example13_directory_operations():
    """Generate code to work with directories"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 13: Directory Operations")
    print("=" * 60)
    
    make_code("""
    Create code that:
    1. Creates a new directory structure: /tmp/project/src/lib
    2. Creates sample Python files in each directory
    3. Lists the directory tree structure
    4. Counts total files and directories
    """)


# ============================================================================
# EXAMPLE 14: Code Generation - String Patterns
# ============================================================================

def example14_regex_patterns():
    """Generate code using regular expressions"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 14: Regular Expressions")
    print("=" * 60)
    
    make_code("""
    Using regex, find and extract:
    1. Email addresses from: "Contact us at john@example.com or jane.doe@company.org"
    2. Phone numbers from: "Call 123-456-7890 or (555) 987-6543"
    3. URLs from: "Visit https://example.com and http://test.org"
    4. Dates in format YYYY-MM-DD from: "2024-01-15, 2025-12-25, 2023-06-30"
    """)


# ============================================================================
# EXAMPLE 15: Code Generation - CSV/Tabular Data
# ============================================================================

def example15_csv_data():
    """Generate code to work with CSV data"""
    from ollama_automation import make_code
    
    print("\n🎯 Example 15: CSV Data Processing")
    print("=" * 60)
    
    make_code("""
    Create and process CSV data:
    1. Create a CSV file with columns: Name, Age, Salary
    2. Add 5 sample employee records
    3. Read the CSV file
    4. Calculate average salary
    5. Find employees older than 30
    6. Save filtered data to a new CSV
    """)


# ============================================================================
# RUNNER - Choose which example to run
# ============================================================================

if __name__ == "__main__":
    import sys
    
    examples = {
        "1": ("File Organization", example1_organize_files),
        "2": ("System Info", example2_system_info),
        "3": ("Search Files", example3_search_files),
        "4": ("Data Processing", example4_data_processing),
        "5": ("Generate Files", example5_generate_files),
        "6": ("Text Processing", example6_text_processing),
        "7": ("Math Operations", example7_math_operations),
        "8": ("List Operations", example8_list_operations),
        "9": ("JSON Processing", example9_json_operations),
        "10": ("Interactive Mode", example10_interactive),
        "11": ("Chained Commands", example11_chained_commands),
        "12": ("Error Handling", example12_error_handling),
        "13": ("Directory Ops", example13_directory_operations),
        "14": ("Regex Patterns", example14_regex_patterns),
        "15": ("CSV Data", example15_csv_data),
    }
    
    print("""
╔════════════════════════════════════════════════════════════╗
║         Ollama Llama 3.2 Automation - Example Scripts      ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    print("Available Examples:\n")
    for num, (name, _) in examples.items():
        print(f"  {num}. {name}")
    
    print("\nUsage:")
    print("  python3 examples.py          # Show this menu")
    print("  python3 examples.py 1        # Run example 1")
    print("  python3 examples.py all      # Run all examples")
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
        
        if choice == "all":
            for num in sorted(examples.keys()):
                try:
                    examples[num][1]()
                    input("\nPress Enter for next example...")
                except KeyboardInterrupt:
                    print("\n\nStopped by user")
                    break
        elif choice in examples:
            examples[choice][1]()
        else:
            print(f"❌ Unknown example: {choice}")
    else:
        print("\nRun with a number to execute an example")
