"""Portfolio Voice Assistant - Entry point."""

import uvicorn

from src.config import Config


def main() -> None:
    config = Config.from_env()
    uvicorn.run(
        "src.server:create_app",
        factory=True,
        host=config.server_host,
        port=config.server_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
