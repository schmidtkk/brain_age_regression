#!/usr/bin/env python3
"""
Task 3 Test Runner

This script runs all unit tests for the Task 3 refactoring project.
It provides comprehensive testing of all components including configuration,
models, data, utils, and training.

Usage:
    python run_tests.py                    # Run all tests
    python run_tests.py --module config    # Run specific module tests
    python run_tests.py --verbose          # Run with verbose output
    python run_tests.py --coverage         # Run with coverage report
"""

import os
import sys
import argparse
import unittest
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import test modules
from task3.tests import (
    test_config,
    test_models,
    test_data,
    test_utils,
    test_training
)


def get_test_suite(module_name=None):
    """Get test suite for specified module or all modules."""
    if module_name:
        # Run specific module tests
        if module_name == "config":
            return unittest.TestLoader().loadTestsFromModule(test_config)
        elif module_name == "models":
            return unittest.TestLoader().loadTestsFromModule(test_models)
        elif module_name == "data":
            return unittest.TestLoader().loadTestsFromModule(test_data)
        elif module_name == "utils":
            return unittest.TestLoader().loadTestsFromModule(test_utils)
        elif module_name == "training":
            return unittest.TestLoader().loadTestsFromModule(test_training)
        else:
            print(f"❌ Unknown module: {module_name}")
            print("Available modules: config, models, data, utils, training")
            sys.exit(1)
    else:
        # Run all tests
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        
        # Add all test modules
        test_modules = [
            test_config,
            test_models,
            test_data,
            test_utils,
            test_training
        ]
        
        for module in test_modules:
            suite.addTests(loader.loadTestsFromModule(module))
        
        return suite


def run_tests(test_suite, verbose=False, coverage=False):
    """Run the test suite."""
    print("🧠 Task 3 Test Suite")
    print("=" * 50)
    
    # Configure test runner
    if verbose:
        verbosity = 2
    else:
        verbosity = 1
    
    # Create test runner
    runner = unittest.TextTestRunner(verbosity=verbosity)
    
    # Run tests
    start_time = time.time()
    result = runner.run(test_suite)
    end_time = time.time()
    
    # Print results
    print("\n" + "=" * 50)
    print("📊 Test Results Summary")
    print("=" * 50)
    
    total_tests = result.testsRun
    failed_tests = len(result.failures)
    error_tests = len(result.errors)
    skipped_tests = len(result.skipped) if hasattr(result, 'skipped') else 0
    
    print(f"   Total tests run: {total_tests}")
    print(f"   Passed: {total_tests - failed_tests - error_tests - skipped_tests}")
    print(f"   Failed: {failed_tests}")
    print(f"   Errors: {error_tests}")
    print(f"   Skipped: {skipped_tests}")
    print(f"   Total time: {end_time - start_time:.2f} seconds")
    
    # Print detailed results if verbose
    if verbose and (failed_tests > 0 or error_tests > 0):
        print("\n" + "=" * 50)
        print("❌ Test Failures and Errors")
        print("=" * 50)
        
        # Print failures
        if failed_tests > 0:
            print(f"\n🔴 Failures ({failed_tests}):")
            for test, traceback in result.failures:
                print(f"   ❌ {test}: {traceback.split('AssertionError:')[-1].strip()}")
        
        # Print errors
        if error_tests > 0:
            print(f"\n🔴 Errors ({error_tests}):")
            for test, traceback in result.errors:
                print(f"   ❌ {test}: {traceback.split('Exception:')[-1].strip()}")
    
    # Return success/failure
    return result.wasSuccessful()


def run_coverage_tests():
    """Run tests with coverage reporting."""
    try:
        import coverage
        
        # Start coverage measurement
        cov = coverage.Coverage()
        cov.start()
        
        # Run all tests
        test_suite = get_test_suite()
        success = run_tests(test_suite, verbose=True)
        
        # Stop coverage measurement
        cov.stop()
        cov.save()
        
        # Generate coverage report
        print("\n" + "=" * 50)
        print("📈 Coverage Report")
        print("=" * 50)
        
        # Print summary
        cov.report()
        
        # Generate HTML report
        html_dir = Path("task3_coverage_html")
        cov.html_report(directory=str(html_dir))
        print(f"\n📁 HTML coverage report generated in: {html_dir}")
        
        return success
        
    except ImportError:
        print("❌ Coverage package not installed. Install with: pip install coverage")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run Task 3 unit tests")
    
    parser.add_argument("--module", type=str, choices=["config", "models", "data", "utils", "training"],
                       help="Run tests for specific module only")
    
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Run tests with verbose output")
    
    parser.add_argument("--coverage", action="store_true",
                       help="Run tests with coverage reporting")
    
    parser.add_argument("--list", action="store_true",
                       help="List all available tests")
    
    args = parser.parse_args()
    
    # List tests if requested
    if args.list:
        print("🧠 Task 3 Available Tests")
        print("=" * 50)
        
        test_modules = [
            ("Configuration", test_config),
            ("Models", test_models),
            ("Data", test_data),
            ("Utils", test_utils),
            ("Training", test_training)
        ]
        
        for module_name, module in test_modules:
            print(f"\n📋 {module_name} Tests:")
            loader = unittest.TestLoader()
            suite = loader.loadTestsFromModule(module)
            
            for test in suite:
                if hasattr(test, '_tests'):
                    for subtest in test._tests:
                        if hasattr(subtest, '_tests'):
                            for subsubtest in subtest._tests:
                                print(f"   • {subsubtest}")
                        else:
                            print(f"   • {subtest}")
                else:
                    print(f"   • {test}")
        
        return
    
    # Check if we're in the right directory
    if not os.path.exists("task3"):
        print("❌ Error: Please run this script from the project root directory")
        print("   Current directory:", os.getcwd())
        print("   Expected to find 'task3/' directory")
        sys.exit(1)
    
    # Run tests
    if args.coverage:
        success = run_coverage_tests()
    else:
        test_suite = get_test_suite(args.module)
        success = run_tests(test_suite, verbose=args.verbose)
    
    # Exit with appropriate code
    if success:
        print("\n✅ All tests passed!")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
