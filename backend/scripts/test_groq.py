from groq import APIConnectionError, APIError, APIStatusError, AuthenticationError, RateLimitError
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.config import Settings


def main() -> int:
    try:
        settings = Settings()
        if not settings.groq_api_key.get_secret_value().strip():
            print("Set GROQ_API_KEY in backend/.env before running this check.")
            return 1

        client = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            timeout=20,
            max_retries=0,
        )
        client.invoke("Reply with OK.")
    except AuthenticationError:
        print("Authentication failed. Check GROQ_API_KEY.")
    except RateLimitError:
        print("Groq rate limit reached. Try again later.")
    except APIConnectionError:
        print("Could not reach Groq. Check your connection and try again.")
    except APIStatusError as error:
        print(f"Groq returned HTTP {error.status_code}. Check GROQ_MODEL and account access.")
    except APIError:
        print("Groq request failed. Try again later.")
    except ValidationError:
        print("Invalid configuration. Compare backend/.env with .env.example.")
    else:
        print(f"Groq connection successful ({settings.groq_model}).")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
