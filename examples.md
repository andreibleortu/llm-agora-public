# LLM Agora Examples

This document provides example commands for running diverse discussions with LLM Agora.

## Running a Discussion

Basic syntax:
```bash
python agora.py --topic "Your topic here" --turns 40 --agent-config agents.yaml --model "google/gemma-3-12b-it"
```

## Sample Topics by Category

### Technology & Innovation

```bash
# Emerging Technologies
python agora.py --topic "The implications of quantum computing on cryptography and security" --turns 40 --agent-config agents.yaml

# AI Ethics
python agora.py --topic "Should artificial general intelligence have rights and moral consideration?" --turns 40 --agent-config agents.yaml

# Future of Computing
python agora.py --topic "Post-silicon computing: biological, quantum, or something else entirely?" --turns 40 --agent-config agents.yaml

# Human-AI Collaboration
python agora.py --topic "Designing symbiotic relationships between humans and artificial intelligence" --turns 40 --agent-config agents.yaml

# Networking
python agora.py --topic "The future of internet protocols. Will IP continue its reign? Something else? Will it all still be pretend - i.e. tunnels, encapsulation? BGP EVPN with VXLAN is the ultimate manifestation of pretend" --turns 40 --agent-config agents.yaml
```

### Society & Culture

```bash
# Social Systems
python agora.py --topic "Reimagining social contracts for the digital age" --turns 40 --agent-config agents.yaml

# Language & Communication
python agora.py --topic "How will communication evolve in a world of AI translation and generation?" --turns 40 --agent-config agents.yaml

# Future of Work
python agora.py --topic "Work, meaning, and identity in a post-scarcity economy" --turns 40 --agent-config agents.yaml

# Governance
python agora.py --topic "Distributed governance systems for global challenges" --turns 40 --agent-config agents.yaml
```

### Science & Knowledge

```bash
# Epistemology
python agora.py --topic "Knowledge creation in the era of large language models and AI research assistants" --turns 40 --agent-config agents.yaml

# Scientific Revolution
python agora.py --topic "What scientific paradigm shifts might occur in the next 50 years?" --turns 40 --agent-config agents.yaml

# Consciousness
python agora.py --topic "Theories of consciousness and their implications for artificial minds" --turns 40 --agent-config agents.yaml

# Complexity
python agora.py --topic "Emergent properties in complex systems: from cells to societies" --turns 40 --agent-config agents.yaml
```

### Philosophy & Abstract Concepts

```bash
# Metaphysics
python agora.py --topic "The nature of reality in a computational universe" --turns 40 --agent-config agents.yaml

# Ethics
python agora.py --topic "Evolving ethical frameworks for unprecedented technological capabilities" --turns 40 --agent-config agents.yaml

# Identity
python agora.py --topic "Self, identity, and continuity in an era of augmented cognition" --turns 40 --agent-config agents.yaml

# Language Creation
python agora.py --topic "Creating a new philosophical language that transcends current conceptual limitations" --turns 40 --agent-config agents.yaml
```

### Creative & Speculative

```bash
# World Building
python agora.py --topic "Design a post-scarcity civilization and its major cultural institutions" --turns 40 --agent-config agents.yaml

# Alternative Physics
python agora.py --topic "Imagine a universe with different fundamental constants and laws of physics" --turns 40 --agent-config agents.yaml

# New Art Forms
python agora.py --topic "Emerging art forms enabled by direct brain-computer interfaces" --turns 40 --agent-config agents.yaml

# Synthetic Biology
python agora.py --topic "Designing novel ecosystems for terraforming other planets" --turns 40 --agent-config agents.yaml
```

## Experiment with Different Models

You can experiment with different Gemma 3 model sizes:

```bash
# Using 4B model
python agora.py --topic "Your topic" --turns 40 --agent-config agents.yaml --model "google/gemma-3-4b-it"

# Using 27B model (requires more GPU memory)
python agora.py --topic "Your topic" --turns 40 --agent-config agents.yaml --model "google/gemma-3-27b-it"
```

Feel free to create your own topics that push the boundaries of collective intelligence and creativity!
