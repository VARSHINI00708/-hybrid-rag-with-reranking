"""
Configurable LLM client adapter supporting Google Gemini, OpenAI, and an honest
development fallback when no API key is configured.

Security & Honesty Guarantees:
- API keys are read exclusively from environment variables via `Settings`.
- Never hardcodes secrets.
- Never pretends a heuristic/extractive fallback is an LLM-generated answer.
"""

from typing import Sequence

from src.config import Settings
from src.generation.prompt_builder import SYSTEM_INSTRUCTION, PromptBuilder
from src.models import GenerationResult, SearchResult

_NOT_FOUND_PHRASE = "not found in the indexed documents"


class LLMClient:
    """Provider-agnostic text generation adapter for grounded RAG responses."""

    def __init__(self, settings: Settings, prompt_builder: PromptBuilder | None = None) -> None:
        self.settings = settings
        self.prompt_builder = prompt_builder or PromptBuilder()

    def active_provider_info(self) -> tuple[str, str, bool]:
        """
        Determine which provider will handle queries.
        Returns: `(provider_name, model_name, is_configured)`.
        """
        pref = self.settings.llm_provider
        has_gemini = bool(self.settings.gemini_api_key)
        has_openai = bool(self.settings.openai_api_key)

        if pref == "gemini":
            return ("gemini", self.settings.gemini_model, has_gemini)
        if pref == "openai":
            return ("openai", self.settings.openai_model, has_openai)
        if pref == "none":
            return ("development-fallback", "extractive-no-llm", False)

        # "auto" mode
        if has_gemini:
            return ("gemini", self.settings.gemini_model, True)
        if has_openai:
            return ("openai", self.settings.openai_model, True)
        return ("development-fallback", "extractive-no-llm", False)

    def generate_answer(
        self,
        query: str,
        contexts: Sequence[SearchResult],
    ) -> GenerationResult:
        """Generate a grounded answer with citations from retrieved contexts."""
        citations = self.prompt_builder.build_citations(contexts)
        user_prompt = self.prompt_builder.build_user_prompt(query=query, contexts=contexts)

        if not contexts:
            provider, model_name, _ = self.active_provider_info()
            return GenerationResult(
                answer=(
                    "The requested information was not found in the indexed documents "
                    "(no matching context chunks were retrieved)."
                ),
                citations=[],
                provider=provider,
                model_name=model_name,
                is_fallback=provider == "development-fallback",
                supported_by_context=False,
                prompt_used=user_prompt,
            )

        provider, model_name, is_configured = self.active_provider_info()

        if not is_configured or provider == "development-fallback":
            return self._development_fallback(
                query=query,
                contexts=contexts,
                citations=citations,
                prompt_used=user_prompt,
                reason=self._missing_key_message(provider),
            )

        try:
            if provider == "gemini":
                answer_text = self._call_gemini(user_prompt, model_name)
            elif provider == "openai":
                answer_text = self._call_openai(user_prompt, model_name)
            else:
                return self._development_fallback(
                    query=query,
                    contexts=contexts,
                    citations=citations,
                    prompt_used=user_prompt,
                    reason=f"Unknown LLM_PROVIDER '{self.settings.llm_provider}'.",
                )

            supported = _NOT_FOUND_PHRASE not in answer_text.lower()
            return GenerationResult(
                answer=answer_text.strip(),
                citations=citations if supported else [],
                provider=provider,
                model_name=model_name,
                is_fallback=False,
                supported_by_context=supported,
                prompt_used=user_prompt,
            )
        except Exception as exc:
            return self._development_fallback(
                query=query,
                contexts=contexts,
                citations=citations,
                prompt_used=user_prompt,
                reason=f"{provider.upper()} API call failed: {exc}",
                error_message=str(exc),
            )

    def _call_gemini(self, user_prompt: str, model_name: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self.settings.llm_temperature,
                max_output_tokens=self.settings.llm_max_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    def _call_openai(self, user_prompt: str, model_name: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("OpenAI returned an empty response.")
        return content

    def _missing_key_message(self, requested_provider: str) -> str:
        if requested_provider == "gemini":
            return (
                "LLM_PROVIDER is set to 'gemini', but GEMINI_API_KEY is not configured in `.env`."
            )
        if requested_provider == "openai":
            return (
                "LLM_PROVIDER is set to 'openai', but OPENAI_API_KEY is not configured in `.env`."
            )
        return (
            "No LLM API key is configured. Set GEMINI_API_KEY or OPENAI_API_KEY in `.env` "
            "to enable synthesized LLM answers."
        )

    def _development_fallback(
        self,
        query: str,
        contexts: Sequence[SearchResult],
        citations: list[dict],
        prompt_used: str,
        reason: str,
        error_message: str | None = None,
    ) -> GenerationResult:
        """
        Clearly labelled non-LLM extractive fallback.
        Allows inspecting retrieved chunks and citations without pretending an LLM ran.
        """
        lines = [
            "**[Development Fallback — No LLM Generation Performed]**",
            f"*{reason}*",
            "",
            f"Top retrieved evidence for: `{query.strip()}`",
            "",
        ]
        for idx, res in enumerate(contexts, start=1):
            snippet = res.chunk.text.strip()
            if len(snippet) > 360:
                snippet = snippet[:357].rstrip() + "..."
            lines.append(
                f"- **[Source {idx}]** (`{res.chunk.filename}`, page {res.chunk.page_number}, "
                f"score `{res.score:.4f}`): {snippet}"
            )

        return GenerationResult(
            answer="\n".join(lines),
            citations=citations,
            provider="development-fallback",
            model_name="extractive-no-llm",
            is_fallback=True,
            supported_by_context=True,
            prompt_used=prompt_used,
            error_message=error_message,
        )
