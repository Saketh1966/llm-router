# Contributing to LLMRouter

Thank you for your interest in contributing to LLMRouter!

## Development Setup
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. Run the backend test suite and linter:
   ```bash
   pytest
   ruff check .
   ```
3. Build or develop the frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## Pull Request Guidelines
- Keep changes focused and modular.
- Add unit and integration tests for any new routing strategy, provider adapter, or resilience policy.
- Ensure `pytest` and `ruff check .` pass without warnings.
- Never commit `.env` files, API keys, or local `.db` artifacts.
