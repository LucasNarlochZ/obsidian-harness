from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Generic, Literal, Protocol, TypedDict, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from .models import FunctionDefinition, ToolDefinition


class ReadFileArguments(BaseModel):
    model_config = ConfigDict(strict=True, json_schema_extra={"additionalProperties": False})

    path: str


class ListDirectoryArguments(ReadFileArguments):
    path: str = Field(description="Directory path")
    recursive: bool = False


class DirectoryEntry(TypedDict):
    name: str
    path: str
    type: Literal["directory", "symlink", "file"]


class DirectoryListing(TypedDict):
    entries: list[DirectoryEntry]
    truncated: bool


Arguments = TypeVar("Arguments", bound=BaseModel)
Result = TypeVar("Result", covariant=True)


class RegisteredTool(Protocol):
    def definition(self) -> ToolDefinition: ...

    def execute(self, arguments: str) -> object: ...


@dataclass(frozen=True)
class Tool(Generic[Arguments, Result]):
    name: str
    description: str
    parameters: type[Arguments]
    handler: Callable[[Arguments], Result]

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            type="function",
            function=FunctionDefinition(
                name=self.name,
                description=self.description,
                parameters=self.parameters.model_json_schema(),
            ),
        )

    def execute(self, arguments: str) -> Result:
        return self.handler(self.parameters.model_validate_json(arguments))


def workspace_path(path: str) -> Path:
    root = Path.cwd().resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Path is outside the workspace")
    return resolved


def read_file(arguments: ReadFileArguments) -> str:
    with open(workspace_path(arguments.path), encoding="utf-8", errors="replace", newline="") as file:
        return file.read()


def list_directory(arguments: ListDirectoryArguments) -> DirectoryListing:
    directories = [str(workspace_path(arguments.path))]
    entries: list[DirectoryEntry] = []
    while directories:
        with os.scandir(directories.pop()) as directory:
            for entry in directory:
                if len(entries) == 100:
                    return {"entries": entries, "truncated": True}
                if entry.is_dir(follow_symlinks=False):
                    kind = "directory"
                    if arguments.recursive:
                        directories.append(entry.path)
                elif entry.is_symlink():
                    kind = "symlink"
                else:
                    kind = "file"
                entries.append({"name": entry.name, "path": entry.path, "type": kind})
    return {"entries": entries, "truncated": False}


READ_FILE = Tool(
    name="read_file",
    description="Reads the contents of a file",
    parameters=ReadFileArguments,
    handler=read_file,
)
LIST_DIRECTORY = Tool(
    name="list_directory",
    description="Lists up to 100 files and directories within the workspace, reporting if results were truncated",
    parameters=ListDirectoryArguments,
    handler=list_directory,
)

TOOLS: dict[str, RegisteredTool] = {
    READ_FILE.name: READ_FILE,
    LIST_DIRECTORY.name: LIST_DIRECTORY,
}
