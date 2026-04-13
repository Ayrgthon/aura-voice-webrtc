"""Tool for retrieving portfolio information."""

import json
from pathlib import Path

from google.genai import types

from tools.base import BaseTool


class PortfolioInfoTool(BaseTool):
    name = "portfolio_info"
    description = "Obtiene informacion del portfolio: proyectos, skills, experiencia, educacion o contacto"
    instruction = (
        "Usa portfolio_info cuando el usuario pregunte sobre proyectos, "
        "experiencia laboral, habilidades tecnicas, formacion academica o como contactar. "
        "Siempre basa tu respuesta en los datos retornados por la herramienta."
    )

    def __init__(self) -> None:
        self._data = self._load_portfolio()

    def _load_portfolio(self) -> dict:
        path = Path(__file__).parent.parent / "data" / "portfolio.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def get_parameters(self) -> types.Schema:
        return types.Schema(
            type="OBJECT",
            properties={
                "category": types.Schema(
                    type="STRING",
                    enum=["projects", "skills", "experience", "education", "contact", "summary", "awards", "interests", "all"],
                    description="Categoria de informacion solicitada",
                )
            },
            required=["category"],
        )

    def execute(self, **kwargs) -> str:
        category = kwargs.get("category", "all")

        if category == "all":
            result = self._data
        elif category in self._data:
            result = {category: self._data[category]}
        else:
            result = {"error": f"Categoria '{category}' no encontrada"}

        return json.dumps({
            "ok": True,
            "data": result,
            "next_step": (
                "Responde al usuario con la informacion solicitada de forma natural y conversacional. "
                "No leas los datos de forma literal, resúmelos de manera amigable. "
                "Si pregunta por proyectos, menciona los mas relevantes. "
                "Si pregunta por skills, agrúpalos por categoria."
            ),
        }, ensure_ascii=False)
