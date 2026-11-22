import inspect
import json
from typing import Callable, Dict, Any, List, Optional, Union, get_args, get_origin, get_type_hints

class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Callable[..., Any]
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }

    def execute(self, **kwargs) -> Any:
        return self.func(**kwargs)

def _pytype_to_jsontype(t: Any) -> str:
    origin = get_origin(t)
    if origin is Union:
        args = [a for a in get_args(t) if a is not type(None)]
        if args:
            return _pytype_to_jsontype(args[0])
    if origin in (list, List):
        return "array"
    if origin in (dict, Dict):
        return "object"
    if t in (int, float):
        return "number" if t is float else "integer"
    elif t is bool:
        return "boolean"
    elif t is str:
        return "string"
    elif t in (list, List):
        return "array"
    elif t in (dict, Dict):
        return "object"
    return "string"

def tool(
    name: Optional[str] = None,
    description: Optional[str] = None
):
    """
    Decorator to convert a Python function into an Agent Tool with automatic schema generation.
    """
    def decorator(fn: Callable[..., Any]) -> Tool:
        tool_name = name or fn.__name__
        tool_desc = description or (inspect.getdoc(fn) or f"Execute {tool_name}").strip()

        sig = inspect.signature(fn)
        type_hints = get_type_hints(fn) if hasattr(fn, "__annotations__") else {}

        properties: Dict[str, Any] = {}
        required: List[str] = []

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            param_type = type_hints.get(param_name, str)
            json_type = _pytype_to_jsontype(param_type)
            
            properties[param_name] = {
                "type": json_type,
                "description": f"Parameter '{param_name}'"
            }

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        parameters_schema = {
            "type": "object",
            "properties": properties,
            "required": required
        }

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=parameters_schema,
            func=fn
        )

    return decorator

class ToolRegistry:
    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        if tools:
            for t in tools:
                self.register(t)

    def register(self, t: Tool) -> None:
        self._tools[t.name] = t

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        t = self.get(name)
        if not t:
            return json.dumps({"error": f"Tool '{name}' not found."})
        try:
            result = t.execute(**arguments)
            if isinstance(result, (dict, list, int, float, bool)):
                return json.dumps(result, ensure_ascii=False)
            return str(result)
        except Exception as e:
            return json.dumps({"error": f"Exception executing tool '{name}': {str(e)}"})
