import os
import json
import time
import torch
import logging
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

import yaml

from transformers import AutoProcessor, Gemma3ForConditionalGeneration, logging as transformers_logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("agora.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
transformers_logging.set_verbosity_error()


class Agent:
    def __init__(self, name: str, role: str, persona: str):
        """
        Initialize an agent with a specific identity and persona.

        Args:
            name: The name of the agent
            role: The role the agent plays in the conversation
            persona: A detailed description of the agent's personality and behavior
        """
        self.name = name
        self.role = role
        self.persona = persona
        self.memory = []  # Store agent's conversation turns

    def add_to_memory(self, message: str):
        """Add a message to the agent's memory."""
        self.memory.append(message)

    def __str__(self):
        return f"{self.name} ({self.role})"


class LLMAgora:
    def __init__(self, model_name: str = "google/gemma-3-12b-it", agent_config: Optional[str] = None):
        """
        Initialize the LLM Agora with a specific model.

        Args:
            model_name: Name of the Hugging Face model to use
            agent_config: Optional path to a YAML file with agent definitions
        """
        self.model_name = model_name
        self.agent_config = agent_config
        self.agents = self._create_agents()
        self.conversation_history = []  # This will now store the full conversation for saving
        self.max_model_tokens = 128000  # Gemma-3 context window size
        self.max_history_tokens = int(self.max_model_tokens * 0.90)
        self.max_generation_tokens = 1024  # Max tokens to generate per response
        self.run_id = None  # Initialize run_id

        # Create directory for saving conversations
        os.makedirs("conversations", exist_ok=True)

        # Initialize model and processor
        logger.info(f"Loading model {model_name}...")
        self._load_model()

    def _generate_unique_run_id(self, topic: str) -> str:
        """
        Generate a unique run ID in the format: date_time_FirstPromptWord_LastPromptWord_sha256sum-of-topic
        
        Args:
            topic: The discussion topic
            
        Returns:
            A unique run ID string
        """
        # Get date and time
        date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Get first and last words
        words = topic.replace(".", "").replace(",", "").replace("?", "").replace("!", "").split()
        first_word = words[0] if words else "NoTopic"
        last_word = words[-1] if words else "NoTopic"
        
        # Generate SHA256 hash of the entire topic
        topic_hash = hashlib.sha256(topic.encode('utf-8')).hexdigest()[:16]
        
        # Create the unique run ID
        unique_id = f"{date_time}_{first_word}_{last_word}_{topic_hash}"
        
        logger.info(f"Generated unique run ID: {unique_id}")
        return unique_id

    def _load_model(self):
        """Load the model and processor."""
        start_time = time.time()

        # Load model with device mapping for multi-GPU support
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )

        # Load processor for chat formatting
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.processor.tokenizer.padding_side = "left"

        loading_time = time.time() - start_time
        logger.info(f"Model loaded in {loading_time:.2f} seconds.")

        # Test if model is using multiple GPUs
        gpu_info = "Unknown"
        if hasattr(self.model, "hf_device_map"):
            gpu_info = f"Device map: {self.model.hf_device_map}"
        logger.info(f"Model distribution: {gpu_info}")

        # Pre-warm the model
        logger.info("Pre-warming the model...")
        self._pre_warm_model()

    def _pre_warm_model(self):
        """Run a simple generation to pre-warm the model."""
        warm_up_message = [
            {"role": "user", "content": [
                {"type": "text", "text": "Hello, how are you?"}]}
        ]

        inputs = self.processor.apply_chat_template(
            warm_up_message,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding="longest",
            pad_to_multiple_of=8
        ).to(self.model.device)

        with torch.inference_mode():
            _ = self.model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )

        logger.info("Model pre-warming complete.")

    def _create_agents(self) -> List[Agent]:
        """Create a set of agents loaded from YAML only."""
        if self.agent_config and os.path.exists(self.agent_config):
            with open(self.agent_config, "r") as f:
                agent_defs = yaml.safe_load(f)
            agents = []
            for agent in agent_defs.get("agents", []):
                agents.append(Agent(
                    agent.get("name", "Unknown"),
                    agent.get("role", "Participant"),
                    agent.get("persona", "")
                ))
            if agents:
                return agents
            else:
                raise ValueError("No agents found in YAML config.")
        else:
            raise ValueError(
                "Agent YAML config file must be provided via --agent-config and must exist.")

    def _generate_agent_message(self, agent: Agent, prompt: str) -> tuple[str, str]:
        """
        Helper to generate a message for an agent given a prompt.

        Args:
            agent: The agent generating the message
            prompt: The prompt to use

        Returns:
            A tuple containing the generated message (str) and the prompt used (str).
        """
        agent_messages = [
            {"role": "system", "content": [
                {"type": "text", "text": agent.persona}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        inputs = self.processor.apply_chat_template(
            agent_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding="longest",
            pad_to_multiple_of=8
        ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_generation_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        response = self.processor.decode(new_tokens, skip_special_tokens=True)
        return response, prompt

    def generate_response(self, agent: Agent, topic: str, current_turn: int = 0, max_turns: int = 0) -> tuple[str, str]:
        """
        Generate a response from a specific agent on the current topic with turn information.

        Args:
            agent: The agent to generate a response for
            topic: The topic of discussion
            current_turn: The current turn number (optional)
            max_turns: The maximum number of turns (optional)

        Returns:
            A tuple containing the generated response (str) and the prompt used (str).
        """
        if agent.role == "Moderator":
            prompt = self._prepare_moderator_prompt(
                agent, topic, current_turn, max_turns)
        else:
            prompt = self._prepare_agent_prompt(
                agent, topic, current_turn, max_turns)

        start_time = time.time()
        response, used_prompt = self._generate_agent_message(agent, prompt)
        generation_time = time.time() - start_time
        logger.info(
            f"Response generated for {agent.name} in {generation_time:.2f} seconds.")
        return response, used_prompt

    def start_discussion(self, topic: str, max_turns: int = 10):
        """
        Start a discussion among agents on a specific topic.

        Args:
            topic: The topic of discussion
            max_turns: Maximum number of conversation turns
        """
        logger.info(f"Starting discussion on topic: {topic}")
        self.run_id = self._generate_unique_run_id(topic)  # Generate unique run_id
        self.conversation_history = []

        moderator = self.agents[0]
        logger.info(f"{moderator.name} will start the discussion.")

        moderator_prompt = f"""
Topic: {topic}

You are the moderator of an expert panel discussion on the topic: "{topic}".
Introduce this specific topic to the panel with an engaging question or framing.
Establish that this is a gathering of brilliant minds with deep expertise specifically on "{topic}".
Encourage creative, intellectually rigorous exploration of this topic from multiple perspectives.
Your introduction should be intellectually stimulating and boundary-pushing, but focused specifically on "{topic}".
Keep your introduction concise (3-4 sentences) and explain that each expert will take turns speaking.
Mention that the group should work toward reaching a conclusion by the end of the discussion (after {max_turns} turns).
"""

        intro_message, intro_prompt = self._generate_agent_message(
            moderator, moderator_prompt)
        self._add_message(moderator, intro_message, intro_prompt, topic, 0, max_turns)
        print(f"\n{moderator.name}: {intro_message}")

        actual_turns = max_turns - 1

        for turn in range(1, actual_turns + 1):
            participant_index = (turn - 1) % (len(self.agents) - 1)
            current_agent = self.agents[participant_index + 1]

            logger.info(
                f"Turn {turn}/{max_turns}: {current_agent.name} is responding...")
            response, used_prompt = self.generate_response(
                current_agent, topic, turn, max_turns)

            self._add_message(current_agent, response, used_prompt, topic, turn, max_turns)

            print(f"\n{current_agent.name} (Turn {turn}/{max_turns}): {response}")

            time.sleep(1)

        logger.info(
            f"Final Turn {max_turns}/{max_turns}: {moderator.name} is concluding...")

        conclusion_prompt_text = self._prepare_conclusion_prompt(
            moderator, topic, max_turns)
        conclusion, final_prompt = self._generate_agent_message(moderator, conclusion_prompt_text)

        self._add_message(moderator, conclusion, final_prompt, topic, max_turns, max_turns)

        print(
            f"\n{moderator.name} (Final Turn {max_turns}/{max_turns} - Conclusion): {conclusion}")

        self._save_conversation()
        logger.info(f"Discussion completed and saved to conversations/{self.run_id}.json")

    def _get_adaptive_context(self) -> str:
        """
        Get an adaptive context from the conversation history, trimming older messages
        to fit within token limits.

        Returns:
            A string containing the relevant conversation history.
        """
        if not self.conversation_history:
            return "The discussion is just beginning."

        context_turns = []
        total_tokens = 0
        for turn_data in reversed(self.conversation_history):
            turn_text = f"\n{turn_data['agent_name']} ({turn_data['agent_role']}): {turn_data['message']}"
            turn_tokens = len(turn_text) // 4

            if total_tokens + turn_tokens <= self.max_history_tokens:
                context_turns.append(turn_text)
                total_tokens += turn_tokens
            else:
                logger.warning(
                    f"Context limit (~{self.max_history_tokens} tokens, 90% of max) reached. Trimming older history.")
                break

        context = "".join(reversed(context_turns))

        if len(context_turns) < len(self.conversation_history):
            context = "[Some older messages omitted due to context length]\n..." + context

        logger.info(
            f"Adaptive context generated with ~{total_tokens} tokens from {len(context_turns)} turns (limit: {self.max_history_tokens}).")
        return context if context else "The discussion is just beginning."

    def _clean_prompt_for_saving(self, prompt: str) -> str:
        """
        Remove the conversation history from the prompt for more efficient storage.
        
        Args:
            prompt: The full prompt with conversation history
            
        Returns:
            A cleaned prompt without the conversation history section
        """
        # Split by the conversation history section
        if "Conversation History (most recent messages first):" in prompt:
            parts = prompt.split("Conversation History (most recent messages first):")
            # Further split the second part to find where instructions begin
            if "---" in parts[1]:
                instructions = parts[1].split("---", 1)[1]
                # Combine the first part with the instructions
                return parts[0] + "---" + instructions
        
        # If the format is different or no conversation history found, return the original
        return prompt

    def _add_message(self, agent: Agent, message: str, prompt: str, topic: str, current_turn: int, max_turns: int):
        """
        Add a message to the conversation history list and save immediately.

        Args:
            agent: The agent who generated the message
            message: The content of the message
            prompt: The prompt used to generate the message
            topic: The topic of discussion (for saving metadata)
            current_turn: The current turn number (for saving metadata)
            max_turns: The maximum number of turns (for saving metadata)
        """
        timestamp = datetime.now().isoformat()
        
        # Clean the prompt before saving to remove conversation history
        cleaned_prompt = self._clean_prompt_for_saving(prompt)

        message_data = {
            "run_id": self.run_id,
            "topic": topic,
            "current_turn": current_turn,
            "max_turns": max_turns,
            "agent_name": agent.name,
            "agent_role": agent.role,
            "timestamp": timestamp,
            "message": message,
            "prompt": cleaned_prompt
        }
        self.conversation_history.append(message_data)
        agent.add_to_memory(f"{agent.name}: {message}")
        
        # Save the conversation after each new message is added
        self._save_conversation()

    def _prepare_agent_prompt(self, agent: Agent, topic: str, current_turn: int, max_turns: int) -> str:
        """Prepare the prompt for a regular agent."""
        context = self._get_adaptive_context()
        prompt = f"""
You are {agent.name}, a {agent.role}.
Your persona: {agent.persona}

Current Discussion Topic: "{topic}"
Conversation History (most recent messages first):
{context}

---
Instructions for {agent.name}:
This is turn {current_turn} out of {max_turns}. The discussion will conclude after turn {max_turns}.
IMPORTANT: The group MUST collaboratively develop and agree on a concrete final proposal, plan, or framework regarding "{topic}" by the end of the allotted turns.
In your response, always work toward building, refining, or negotiating the group's final proposal.
Address the previous speaker if relevant, build upon the discussion, and offer your unique perspective based on your role and persona.
Keep your response focused on the topic and aim for approximately 200 words.
Do not repeat the persona description or instructions in your response. Just provide your contribution to the discussion.
Your response:
"""
        return prompt

    def _prepare_moderator_prompt(self, agent: Agent, topic: str, current_turn: int, max_turns: int) -> str:
        """Prepare the prompt for the moderator."""
        context = self._get_adaptive_context()
        prompt = f"""
You are {agent.name}, the {agent.role} of this expert panel discussion.
Your persona: {agent.persona}

Current Discussion Topic: "{topic}"
Conversation History (most recent messages first):
{context}

---
Instructions for {agent.name} (Moderator):
This is turn {current_turn} out of {max_turns}. The discussion will conclude after turn {max_turns}.
IMPORTANT: Remind the group that they MUST collaboratively develop and agree on a concrete final proposal, plan, or framework regarding "{topic}" by the end of the allotted turns.
Guide the discussion to ensure progress toward this collective proposal.
You might summarize key points, pose a clarifying or challenging question to the next speaker, or redirect the conversation if needed.
Keep the panel focused on exploring the topic "{topic}" deeply and creatively.
Keep your contribution concise and facilitate the flow.
Your response:
"""
        return prompt

    def _prepare_conclusion_prompt(self, agent: Agent, topic: str, max_turns: int) -> str:
        """Prepare the prompt for the moderator's final conclusion."""
        context = self._get_adaptive_context()
        prompt = f"""
You are {agent.name}, the {agent.role} of this expert panel discussion.
Your persona: {agent.persona}

Current Discussion Topic: "{topic}"
The discussion has reached its final turn ({max_turns}/{max_turns}).
Conversation History (most recent messages first):
{context}

---
Instructions for {agent.name} (Moderator - Final Conclusion):
Synthesize the key insights, agreements, disagreements, and potential next steps that emerged during the discussion on "{topic}".
Provide a concise concluding statement that wraps up the panel discussion.
This conversation was part of a paper called "Agora Digitală: Emergența Raționamentului Colectiv în Dialogurile Multi-LLM".
Think about whether this conversation has contributed to the emergence of collective reasoning.
Think about whether this discussion has shown collective reasoning of LLMs, more than the sum of its parts.
Acknowledge the contributions of the experts.
IMPORTANT: As Socrates, you MUST present the group's final proposal, plan, or framework as the outcome of the discussion. Clearly articulate the agreed-upon proposal/report in your conclusion.
Your concluding response:
"""
        return prompt

    def _save_conversation(self):
        """Save the entire conversation history to a single JSON file after each turn."""
        if not self.run_id:
            logger.error("Cannot save conversation without a run_id.")
            return

        filepath = Path("conversations") / f"{self.run_id}.json"
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.conversation_history, f, indent=4, ensure_ascii=False)
            logger.debug(f"Conversation saved/updated with {len(self.conversation_history)} messages to {filepath}")
        except Exception as e:
            logger.error(f"Error saving conversation to {filepath}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an LLM Agora discussion.")
    parser.add_argument("--model", type=str, default="google/gemma-3-12b-it",
                        help="Name of the Hugging Face model to use.")
    parser.add_argument("--topic", type=str, required=True,
                        help="The topic for the discussion.")
    parser.add_argument("--turns", type=int, default=10,
                        help="Maximum number of turns in the discussion.")
    parser.add_argument("--agent-config", type=str, default="agents.yaml",
                        help="Path to the YAML file defining the agents.")

    args = parser.parse_args()

    try:
        agora = LLMAgora(model_name=args.model, agent_config=args.agent_config)
        agora.start_discussion(topic=args.topic, max_turns=args.turns)
    except ValueError as e:
        logger.error(f"Initialization Error: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)
