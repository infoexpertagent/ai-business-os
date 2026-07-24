# AI Business OS

An AI-powered business operating system with specialized AI agents for different business functions.

## Overview

AI Business OS is a modular system of AI agents designed to automate various business functions:
- **Research Agent**: Market research and competitive analysis
- **Monitor Agent**: Business metrics and KPI monitoring  
- **Content Agent**: Content creation and social media management
- **Publisher Agent**: Content distribution and publishing
- **Analytics Agent**: Data analysis and reporting
- **Shared Module**: Common utilities and shared components

## Directory Structure

```
├── .claude/                  # Claude Code configuration
├── .github/                  # GitHub Actions workflows
│   └── workflows/
├── apps/
│   ├── research/             # Research Agent
│   ├── monitor/              # Monitor Agent
│   ├── content/              # Content Agent
│   ├── publisher/            # Publisher Agent
│   ├── analytics/            # Analytics Agent
│   └── shared/               # Shared components
├── config/                   # Configuration files
├── prompts/                  # Prompt templates
└── CLAUDE.md                 # This file
```

## Development Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment variables in `.env`:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. Run individual agents:
   ```bash
   # Research Agent
   python -m apps.research.main
   
   # Monitor Agent
   python -m apps.monitor.main
   
   # Content Agent
   python -m apps.content.main
   
   # Publisher Agent
   python -m apps.publisher.main
   
   # Analytics Agent
   python -m apps.analytics.main
   ```

## Architecture

Each agent follows a similar structure:
- `main.py`: Entry point
- `agent.py`: Core agent logic
- `tools/`: Specialized tools
- `config.py`: Configuration
- `utils.py`: Utility functions

## Configuration

Configuration is managed through environment variables and config files in the `config/` directory.

## Deployment

GitHub Actions workflows are available in `.github/workflows/` for CI/CD pipelines.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT