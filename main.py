import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.ui.menu import MainMenu


def main():
    try:
        app = MainMenu()
        app.run()
    except KeyboardInterrupt:
        print("\n\n[EXIT] Session terminated by user. Goodbye, Architect.")
        sys.exit(0)


if __name__ == "__main__":
    main()
