from abc import ABC, abstractmethod

from google.genai import types


class BaseTool(ABC):
    name: str = ""
    description: str = ""
    instruction: str = ""

    def get_parameters(self) -> types.Schema:
        return types.Schema(type="OBJECT", properties={})

    def get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters=self.get_parameters(),
        )

    @abstractmethod
    def execute(self, **kwargs) -> str: ...
