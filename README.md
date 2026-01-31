# Agora Digitală: Multi-Agent LLM Collective Reasoning Platform

**Agora Digitală** (Digital Agora) is a platform for orchestrating extended multi-agent conversations between Large Language Models (LLMs) to explore complex topics through collective reasoning.

This repository contains the code and conversation data from the research paper:

**"Agora Digitală: Emergența Raționamentului Colectiv în Dialogurile Multi-LLM"**  
*Andrei-Alexandru Bleorțu, Cesar Petrescu*  
Faculty of Automatic Control and Computers, Politehnica University of Bucharest

## Overview

The platform enables:
- **Multi-agent discussions** with up to 30 specialized LLM agents
- **Role-based personas** (ethicists, engineers, sociologists, philosophers, etc.)
- **Extended conversations** (150 turns) exploring complex, interdisciplinary topics
- **Adaptive context management** for long-form dialogue
- **Moderated synthesis** with collective reasoning emergence

## Key Features

### Architecture
- **Agent System**: YAML-configured agents with distinct roles, names, and personas
- **Moderator**: Socrates guides discussion flow and synthesizes conclusions
- **Synthesizer**: Maya identifies convergence and integrates ideas
- **Turn-based orchestration**: Sequential contributions building on prior dialogue
- **Context adaptation**: Dynamic history management for 128K token window

### Technical Implementation
- **Model**: Google Gemma 3 12B Instruct (bfloat16)
- **Framework**: Hugging Face Transformers with multi-GPU support
- **Infrastructure**: Designed for NVIDIA DGX H100 (adaptable to other GPUs)
- **Scheduling**: Slurm batch scripts for HPC environments

### Generation Parameters
- Temperature: 0.7
- Top-p: 0.9
- Repetition penalty: 1.1
- Max new tokens: 1024 per response

## Installation

### Requirements
- Python 3.8+
- CUDA-compatible GPU (16GB+ VRAM recommended; multi-GPU supported)
- ~24GB disk space for model weights

### Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd public
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have access to Hugging Face models:
```bash
huggingface-cli login
```

## Usage

### Basic Example

```bash
python agora.py \
  --topic "Your discussion topic here" \
  --turns 40 \
  --agent-config agents.yaml \
  --model google/gemma-3-12b-it
```

### Command-line Arguments

- `--topic`: Discussion topic (required)
- `--turns`: Number of conversation turns (default: 10)
- `--agent-config`: Path to agent YAML configuration (default: agents.yaml)
- `--model`: Hugging Face model name (default: google/gemma-3-12b-it)

### Example Topics

See `examples.md` for diverse example topics spanning:
- AI ethics and governance
- Network architecture and protocols
- Social systems and economics
- Philosophy and epistemology
- Speculative futures and world-building

### HPC/Slurm Usage

For running multiple topics in batch on HPC systems:

```bash
sbatch run_agora.slurm.example
```

Edit the example Slurm script to:
- Adjust GPU/memory allocation (`#SBATCH` directives)
- Modify topics array
- Set your conda environment name
- Configure paths

## Conversation Data

This repository includes **24 complete conversation logs** from the research paper (150 turns each), covering topics such as:
- Ethical frameworks for AGI
- Global poverty eradication strategies
- 5G/6G network slicing and QoS
- IoT protocols and security
- 22nd-century governance systems
- Privacy vs. security balance
- Future of internet protocols
- And more...

Conversations are stored as JSON in `conversations/` with metadata:
- Run ID, timestamps, topics
- Agent names, roles, and messages
- Prompts used (cleaned for storage efficiency)

## Conversation Viewer

Open `view_conversations.html` in a browser to explore the conversation logs with:
- Interactive navigation
- Agent role highlighting
- Turn-by-turn progression
- Search and filtering

## Agent Configuration

Agents are defined in `agents.yaml` with:

```yaml
agents:
  - name: "Socrates"
    role: "Moderator"
    persona: "Detailed persona description..."
  - name: "Ada"
    role: "Systems Engineer"
    persona: "Detailed persona description..."
  # ... more agents
```

The default configuration includes 30 diverse expert roles covering:
- Technical domains (engineering, architecture, security)
- Research fields (physics, biology, computer science)
- Humanities (philosophy, sociology, ethics)
- Creative and systems-thinking perspectives

## Research Context

This code implements the experimental platform described in our paper exploring:

1. **Collective Reasoning Emergence**: Do multi-agent LLM systems exhibit reasoning beyond individual capabilities?
2. **Collaborative Pattern Formation**: What interaction patterns emerge in extended dialogues?
3. **Consensus Building**: How do agents negotiate tensions and converge on frameworks?
4. **Role-Based Argumentation**: How do specialized personas shape discussion dynamics?

### Key Findings

The paper identifies patterns of:
- **Iterative construction** ("Yes, and..." dynamics)
- **Specialized argumentation** (role-based expertise)
- **Tension identification** between competing objectives
- **Convergence** toward multi-layered solutions

### Limitations Observed

- Tendency toward easy consensus (lack of deep conflict)
- Dependence on prescribed roles
- Absence of realistic constraints
- "Committee creep" in proposed solutions

See the paper for detailed analysis and discussion.

## Output Format

Conversations are saved to `conversations/<run_id>.json` with the format:

```json
[
  {
    "run_id": "20250429_193350_Imagine_implementation_da82f66a375c53ec",
    "topic": "...",
    "current_turn": 0,
    "max_turns": 150,
    "agent_name": "Socrates",
    "agent_role": "Moderator",
    "timestamp": "2025-04-29T19:33:50.123456",
    "message": "Welcome to our discussion...",
    "prompt": "You are Socrates..."
  },
  // ... more turns
]
```

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{bleortu2025agora,
  title={Agora Digitală: Emergența Raționamentului Colectiv în Dialogurile Multi-LLM},
  author={Bleorțu, Andrei-Alexandru and Petrescu, Cesar},
  journal={Research Paper},
  year={2025},
  institution={Faculty of Automatic Control and Computers, Politehnica University of Bucharest},
  supervisor={Toboșaru, Mircea}
}
```

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0) - see the LICENSE file for details.

## Acknowledgments

- Supervised by Mircea Toboșaru
- Computational resources: NVIDIA DGX H100, Faculty of Automatic Control and Computers, UPB
- Model: Google Gemma 3 via Hugging Face

## Contact

For questions or collaboration:
- Andrei-Alexandru Bleorțu: andrei.bleortu@stud.acs.upb.ro
- Cesar Petrescu: cesar.petrescu@stud.acs.upb.ro

## Contributing

Contributions are welcome! Areas for future development:
- Support for other LLM backends (OpenAI, Anthropic, local models)
- Alternative interaction patterns (less structured, adversarial)
- Validation mechanisms and external grounding
- Comparative analysis tools
- Web-based interface for real-time monitoring

---

**Note**: This platform is a research tool for exploring collective reasoning in AI systems. Generated content should be validated independently and is not a substitute for human expertise or judgment.
