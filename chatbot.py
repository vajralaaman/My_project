"""
Company Chatbot using Python, Flask, and a local Hugging Face-compatible model.
This chatbot answers questions strictly based on company.txt to prevent hallucinations.
"""

import os
from pathlib import Path
from typing import List, Tuple
import re
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request

# Load environment variables from .env file if present
load_dotenv()

# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================

LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "").strip()
MODEL_ID = os.getenv("MODEL_ID", "gpt2").strip()  # Default to gpt2, can be changed to any transformer model
DEVICE = os.getenv("DEVICE", "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("CUDA_HOME") else "cpu")
COMPANY_FILE = Path("company.txt")
DEBUG_MODE = True
PORT = int(os.getenv("PORT", "7861"))
MODELS_CACHE_DIR = Path("./models")  # Local directory to cache downloaded models

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def download_model_direct(model_id: str, cache_dir: Path = MODELS_CACHE_DIR) -> Path:
    """
    Download a transformer model directly using the transformers library.
    
    Args:
        model_id: Model identifier (e.g., "gpt2", "mistralai/Mistral-7B-v0.1")
        cache_dir: Directory to cache the model locally
        
    Returns:
        Path: Path to the downloaded model directory
        
    Raises:
        Exception: If model download fails
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = cache_dir / model_id.replace("/", "_")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"📥 Downloading model '{model_id}' using transformers library...")
        model_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        cache_dir_str = str(cache_dir)

        # Download tokenizer and model weights into the local Hugging Face cache
        print("  → Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=cache_dir_str,
        )

        print("  → Downloading model weights...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=model_dtype,
            cache_dir=cache_dir_str,
        )

        # Save locally for repeatable offline inference
        print(f"  → Saving to {model_save_path}...")
        model_save_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(model_save_path)

        print(f"✅ Model downloaded and cached at: {model_save_path}")
        return model_save_path
    except Exception as e:
        raise Exception(f"Failed to download model '{model_id}': {str(e)}")


def get_model_path(model_id: str = MODEL_ID, local_override: str = LOCAL_MODEL_PATH) -> Path:
    """
    Get the local model path, downloading if necessary.
    
    Args:
        model_id: Model identifier to download
        local_override: If provided and exists, use this instead
        
    Returns:
        Path: Path to the local model
        
    Raises:
        ValueError: If model cannot be obtained
    """
    # If LOCAL_MODEL_PATH is explicitly provided, use it
    if local_override and Path(local_override).exists():
        print(f"✅ Using provided LOCAL_MODEL_PATH: {local_override}")
        return Path(local_override)
    
    # Check if model is already cached
    model_cache_path = MODELS_CACHE_DIR / model_id.replace("/", "_")
    if model_cache_path.exists():
        print(f"✅ Using cached model at: {model_cache_path}")
        return model_cache_path
    
    # Download the model
    print(f"⚠️  Model not found locally. Downloading '{model_id}'...")
    return download_model_direct(model_id)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================



def load_company_text() -> str:
    """
    Load company information from company.txt file.
    
    Returns:
        str: Content of company.txt
        
    Raises:
        FileNotFoundError: If company.txt doesn't exist
    """
    if not COMPANY_FILE.exists():
        raise FileNotFoundError(
            f"Error: {COMPANY_FILE} not found. Please create it in the project directory."
        )
    
    with open(COMPANY_FILE, "r", encoding="utf-8") as f:
        return f.read()


def make_system_prompt(retrieved_context: str) -> str:
    """
    Create a strong system prompt that enforces strict document-based answering.
    
    Args:
        retrieved_context: Retrieved company document snippets
        
    Returns:
        str: System prompt with context for the model
    """
    return f"""You are a helpful Company Assistant chatbot. You have access to a company knowledge base and must STRICTLY answer questions based ONLY on the provided document snippets.

CRITICAL RULES:
1. ONLY answer questions based on the provided document snippets below
2. If a question cannot be answered from those snippets, respond EXACTLY with: "Sorry, I don't have that information."
3. NEVER use external knowledge or make assumptions
4. NEVER make up information not in the provided snippets
5. When you do answer, cite or quote the relevant section from the snippets
6. Be concise and professional

RELEVANT COMPANY DOCUMENT SNIPPETS:
{retrieved_context}

END OF SNIPPETS

Remember: If the answer is not explicitly in the snippets above, you MUST respond with "Sorry, I don't have that information." Do not guess or use general knowledge."""


def split_company_text(company_text: str, max_chunk_words: int = 220) -> List[str]:
    """
    Split the company document into smaller chunks for retrieval.
    """
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', company_text) if p.strip()]
    chunks: List[str] = []

    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_chunk_words:
            chunks.append(paragraph)
            continue

        for start in range(0, len(words), max_chunk_words // 2):
            chunk = " ".join(words[start:start + max_chunk_words]).strip()
            if chunk:
                chunks.append(chunk)

    return chunks


def score_chunk(query: str, chunk: str) -> int:
    """Score a chunk by overlap with the query."""
    query_tokens = set(re.findall(r"\w+", query.lower()))
    chunk_tokens = set(re.findall(r"\w+", chunk.lower()))
    overlap_score = len(query_tokens & chunk_tokens)

    query_phrases = extract_phrases(query, min_length=3)
    phrase_score = sum(1 for phrase in query_phrases if phrase in chunk.lower())

    return overlap_score + phrase_score * 3


def retrieve_relevant_chunks(query: str, chunks: List[str], top_k: int = 3) -> List[str]:
    """Retrieve the top document chunks most relevant to the question."""
    scored_chunks = [(score_chunk(query, chunk), chunk) for chunk in chunks]
    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    selected = [chunk for score, chunk in scored_chunks if score > 0][:top_k]
    if not selected:
        selected = [chunk for _, chunk in scored_chunks[:top_k]]
    return selected


def extractive_answer_from_chunks(query: str, chunks: List[str], max_sentences: int = 3) -> str:
    """
    Produce a short extractive answer by selecting the highest-overlap sentences
    from the retrieved chunks. This guarantees the output is verbatim from the
    company document (no hallucination).
    """
    if not chunks:
        return ""

    query_tokens = set(re.findall(r"\w+", query.lower()))
    sentence_scores = []

    for chunk_idx, chunk in enumerate(chunks):
        sentences = re.split(r'(?<=[.!?])\s+', chunk.strip())
        for sent in sentences:
            sent_tokens = set(re.findall(r"\w+", sent.lower()))
            # Score by token overlap
            score = len(query_tokens & sent_tokens)
            if score > 0:
                sentence_scores.append((score, chunk_idx, sent.strip()))

    if not sentence_scores:
        return ""

    # Sort by score desc, keep top N
    sentence_scores.sort(key=lambda x: x[0], reverse=True)
    top = sentence_scores[:max_sentences]

    # Return joined sentences with light citation
    parts = []
    for score, idx, sent in top:
        parts.append(sent)

    return " ".join(parts).strip()


def extract_phrases(text: str, min_length: int = 4) -> List[str]:
    """
    Extract phrases of at least min_length words from text.
    
    Args:
        text: Input text
        min_length: Minimum number of words in a phrase
        
    Returns:
        List of extracted phrases
    """
    # Split into sentences first
    sentences = re.split(r'[.!?]+', text)
    phrases = []
    
    for sentence in sentences:
        words = sentence.strip().split()
        # Extract phrases of min_length consecutive words
        for i in range(len(words) - min_length + 1):
            phrase = ' '.join(words[i:i + min_length]).lower()
            phrases.append(phrase)
    
    return phrases


def validate_answer(answer: str, supporting_text: str) -> Tuple[bool, str]:
    """
    Validate that the answer is supported by the provided supporting text.

    We validate against the retrieved snippets passed as `supporting_text` rather
    than the entire company document. This is more robust for RAG: the model
    is prompted with those snippets and its answer should be supported by them.

    The validation is intentionally permissive: it accepts answers that either
    (a) explicitly return the "don't have" message, (b) contain a 4+-word phrase
    that appears verbatim in the supporting text, or (c) have at least two
    significant word overlaps with the supporting text.

    Args:
        answer: The model's answer
        supporting_text: The joined retrieved snippets used to build the prompt

    Returns:
        Tuple: (is_valid, validation_message)
    """
    # Allow the default "no info" response
    if "Sorry, I don't have that information" in answer:
        return True, "Default 'no information' response"

    support_lower = (supporting_text or "").lower()
    answer_lower = (answer or "").lower()

    # Check for verbatim long-phrase match (good indicator of support)
    answer_phrases = extract_phrases(answer, min_length=4)
    for phrase in answer_phrases:
        if phrase and phrase in support_lower:
            return True, f"Phrase match found: '{phrase}'"

    # Fallback: word overlap of significant words (exclude common stop-like words)
    common_words = {
        'the', 'a', 'an', 'is', 'are', 'and', 'or', 'in', 'of', 'to', 'for',
        'at', 'by', 'from', 'with', 'as', 'that', 'this', 'be', 'have', 'has',
        'been', 'was', 'were', 'do', 'does', 'did', 'will', 'would', 'should',
        'could', 'can', 'may', 'might', 'must', 'i', 'you', 'he', 'she', 'it',
        'we', 'they', 'what', 'which', 'who', 'when', 'where', 'why', 'how',
        'about', 'our', 'your', 'their', 'my', 'his', 'her', 'its', 'on', 'up',
        'out', 'if', 'into', 'through', 'after', 'before', 'then', 'now', 'so',
        'but', 'not', 'no', 'yes', 'ok', 'okay', '?'
    }

    answer_words = set(re.findall(r"\w+", answer_lower)) - common_words
    support_words = set(re.findall(r"\w+", support_lower)) - common_words
    significant_overlap = len(answer_words & support_words)

    if significant_overlap >= 2:
        return True, f"Significant overlap: {significant_overlap} words"

    return False, f"Insufficient support (overlap: {significant_overlap}, phrases: {len(answer_phrases)})"


# ============================================================================
# HUGGING FACE CHAT CLASS
# ============================================================================


class HFChat:
    """Wrapper for local Hugging Face-compatible model inference."""

    def __init__(self, local_model_path: str = "", model_id: str = MODEL_ID):
        """
        Initialize the local model client.

        Args:
            local_model_path: Optional local model path override
            model_id: Model identifier to download if no local path provided

        Raises:
            ValueError: If model cannot be loaded
        """
        self.device = DEVICE
        self.local_model = None
        self.tokenizer = None
        self.model = None

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ValueError(
                "Local model inference requires 'torch' and 'transformers'. "
                "Install them in requirements.txt."
            ) from exc

        self.device = "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
        model_dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Get the model path (download if necessary)
        try:
            self.local_model_path = str(get_model_path(model_id, local_model_path))
        except Exception as e:
            raise ValueError(f"Cannot obtain model: {str(e)}")

        tokenizer_kwargs = {
            "trust_remote_code": True,
            "local_files_only": True,
        }
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": model_dtype,
            "local_files_only": True,
        }

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.local_model_path,
            **tokenizer_kwargs,
        )

        if self.device == "cuda":
            model_kwargs["device_map"] = "auto"

        self.local_model = AutoModelForCausalLM.from_pretrained(
            self.local_model_path,
            **model_kwargs,
        )
        self.model = self.local_model_path

    def _build_prompt(self, system_prompt: str, messages: List[dict]) -> str:
        prompt = system_prompt.strip() + "\n\n"
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "").strip()
            if role == "system":
                continue
            prompt += f"{role.capitalize()}: {content}\n"
        prompt += "Assistant:"
        return prompt

    def send_message(
        self,
        system_prompt: str,
        messages: List[dict],
        max_tokens: int = 500,
        temperature: float = 0.3,
    ) -> Tuple[str, str]:
        """
        Send a message to the local model or the Hugging Face API.

        Args:
            system_prompt: System prompt for the model
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens in response
            temperature: Temperature for generation (lower = more deterministic)

        Returns:
            Tuple: (response_text, debug_message)
        """
        debug_msg = f"Using model: {self.model}\n"
        try:
            if self.local_model is None:
                raise ValueError("Local model is not loaded. Check LOCAL_MODEL_PATH and model files.")

            prompt = self._build_prompt(system_prompt, messages)
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            )
            input_ids = inputs["input_ids"].to(self.local_model.device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.local_model.device)

            generate_kwargs = {
                "input_ids": input_ids,
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "do_sample": True,
                "top_p": 0.95,
                "pad_token_id": self.tokenizer.eos_token_id or self.tokenizer.pad_token_id,
            }
            if attention_mask is not None:
                generate_kwargs["attention_mask"] = attention_mask

            outputs = self.local_model.generate(**generate_kwargs)
            generated = outputs[0][input_ids.shape[-1]:]
            answer = self.tokenizer.decode(generated, skip_special_tokens=True)
            debug_msg += "Local model generation completed.\n"
            debug_msg += f"Answer length: {len(answer)} chars"
            return answer.strip(), debug_msg

        except Exception as e:
            error_msg = f"Error during model inference: {str(e)}"
            debug_msg += f"Inference Error: {type(e).__name__}: {str(e)}"
            return error_msg, debug_msg


# ============================================================================
# MAIN CHATBOT LOGIC
# ============================================================================


class CompanyChatbot:
    """Main chatbot class managing chat state and retrieval logic."""

    def __init__(self, local_model_path: str = LOCAL_MODEL_PATH, model_id: str = MODEL_ID):
        """Initialize the chatbot."""
        self.company_text = None
        self.doc_chunks: List[str] = []
        self.hf_chat = None
        self.init_status = "Initializing..."

        try:
            self.company_text = load_company_text()
            self.doc_chunks = split_company_text(self.company_text)

            try:
                # Initialize with model downloading capability
                self.hf_chat = HFChat(local_model_path=local_model_path, model_id=model_id)
                self.init_status = "Ready"
            except ValueError as e:
                self.init_status = f"ERROR: {str(e)}"
        except FileNotFoundError as e:
            self.init_status = f"ERROR: {str(e)}"

    def build_system_prompt(self, question: str) -> Tuple[str, str]:
        """Return (system_prompt, retrieved_context_text) for a question."""
        retrieved_chunks = retrieve_relevant_chunks(question, self.doc_chunks, top_k=3)
        context = "\n\n".join(
            [f"Snippet {idx + 1}:\n{chunk}" for idx, chunk in enumerate(retrieved_chunks)]
        )
        return make_system_prompt(context), context

    def answer_question(self, question: str) -> Tuple[str, str]:
        """Answer a question using retrieved company text and the HF model."""
        if "ERROR" in self.init_status:
            return f"Chatbot initialization failed: {self.init_status}", self.init_status

        if not question or not question.strip():
            return "", "Empty question"

        system_prompt, retrieved_context = self.build_system_prompt(question)

        # First attempt: extractive answer directly from retrieved snippets
        retrieved_chunks = retrieve_relevant_chunks(question, self.doc_chunks, top_k=3)
        extracted = extractive_answer_from_chunks(question, retrieved_chunks, max_sentences=3)
        if extracted:
            debug_message = "Extractive answer from company.txt (verbatim from snippets)"
            return extracted, debug_message

        # Fallback to model generation (deterministic to reduce hallucination)
        messages = [{"role": "user", "content": question}]

        answer, hf_debug = self.hf_chat.send_message(
            system_prompt=system_prompt,
            messages=messages,
            max_tokens=300,
            temperature=0.0,
        )

        is_valid, validation_msg = validate_answer(answer, retrieved_context or (self.company_text or ""))
        if not is_valid:
            answer = "Sorry, I don't have that information."

        debug_message = f"{hf_debug}\nValidation: {validation_msg}"
        return answer, debug_message


# ============================================================================
# FLASK WEB APP SETUP
# ============================================================================

app = Flask(__name__)
chatbot = CompanyChatbot()

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Company Chatbot</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 0; padding: 16px; background: #f6f7fb; }
      .container { max-width: 900px; margin: auto; background: #fff; padding: 24px; border-radius: 12px; box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08); }
      h1 { margin-top: 0; }
      textarea, input[type=text] { width: 100%; padding: 12px; border: 1px solid #d1d5db; border-radius: 8px; }
      button { background: #2563eb; color: white; border: none; border-radius: 8px; padding: 12px 18px; cursor: pointer; }
      button:hover { background: #1d4ed8; }
      .status { margin-bottom: 16px; }
      .box { margin-bottom: 18px; padding: 16px; background: #f3f4f6; border-radius: 10px; }
      .debug { white-space: pre-wrap; }
    </style>
  </head>
  <body>
    <div class="container">
      <h1>🤖 Company Chatbot</h1>
      <p>Ask anything about the company. The model only uses <code>company.txt</code> content via retrieval.</p>
      <div class="status">
        <strong>Status:</strong>
        <span style="color: {{ 'green' if status == 'Ready' else 'red' }};">{{ status }}</span>
      </div>

      <form method="post" action="/ask">
        <label for="question"><strong>Your Question</strong></label>
        <input id="question" name="question" type="text" placeholder="Ask a question about the company..." value="{{ question|default('') }}" required />
        <button type="submit">Send</button>
      </form>

      {% if answer is not none %}
      <div class="box">
        <h2>Answer</h2>
        <p>{{ answer }}</p>
      </div>
      <div class="box debug">
        <h2>Debug</h2>
        <p>{{ debug }}</p>
      </div>
      {% endif %}

      <div class="box">
        <h2>Company File Preview</h2>
        <textarea rows="12" readonly>{{ company_preview }}</textarea>
      </div>

      <p style="font-size: 0.95rem; color: #475569;">If no exact answer exists in the document, the bot returns <strong>Sorry, I don't have that information.</strong></p>
    </div>
  </body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    company_preview = chatbot.company_text[:800] + "..." if chatbot.company_text else "Error loading company file"
    return render_template_string(
        HTML_TEMPLATE,
        status=chatbot.init_status,
        answer=None,
        debug="",
        question="",
        company_preview=company_preview,
    )


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    answer, debug = chatbot.answer_question(question)
    company_preview = chatbot.company_text[:800] + "..." if chatbot.company_text else "Error loading company file"
    return render_template_string(
        HTML_TEMPLATE,
        status=chatbot.init_status,
        answer=answer,
        debug=debug,
        question=question,
        company_preview=company_preview,
    )


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(force=True, silent=True) or {}
    question = (data.get("question") or "").strip()
    answer, debug = chatbot.answer_question(question)
    return jsonify({"question": question, "answer": answer, "debug": debug, "status": chatbot.init_status})


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================


def main():
    print("🚀 Starting Company Chatbot Web App...")
    print(f"   Model ID: {MODEL_ID}")
    print(f"   Local model path override: {LOCAL_MODEL_PATH if LOCAL_MODEL_PATH else 'None (will download)'}")
    print(f"   Models cache directory: {MODELS_CACHE_DIR}")
    print(f"   Company file: {COMPANY_FILE}")
    print(f"   Device: {DEVICE}")
    print(f"   Listening on http://127.0.0.1:{PORT}")
    print("\n⚠️  First startup will download the model (no HF API used)")
    print("   Downloaded models are cached in ./models/ for reuse\n")
    app.run(host="127.0.0.1", port=PORT, debug=DEBUG_MODE)


if __name__ == "__main__":
    main()
