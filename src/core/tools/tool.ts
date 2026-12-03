import { readFile } from "node:fs/promises";
import { z } from "zod";
import { readdir } from "node:fs/promises";
import { resolve, join } from "node:path";

interface ToolDefinition<T extends z.ZodType> {
  name: string;
  description: string;
  parameters: T;
  execute: (args: z.infer<T>) => Promise<unknown>;
}

export interface Tool {
  name: string;
  description: string;
  parameters: z.ZodType;
  execute: (args: unknown) => Promise<unknown>;
}

export function defineTool<T extends z.ZodType>(
  definition: ToolDefinition<T>,
): Tool {
  return {
    name: definition.name,
    description: definition.description,
    parameters: definition.parameters,
    execute: async (args: unknown) => {
      const parsed = definition.parameters.parse(args);
      return definition.execute(parsed);
    },
  };
}

export type ToolRegistry = Record<string, Tool>;

export const readFileTool = defineTool({
  name: "read_file",
  description: "Reads the contents of a file",
  parameters: z.object({
    path: z.string(),
  }),
  execute: async ({ path }) => {
    return readFile(path, "utf-8");
  },
});

export const listDirectoryTool = defineTool({
  name: "list_directory",
  description: "Lists files and directories at a given path",
  parameters: z.object({
    path: z.string().describe("Directory path"),
    recursive: z.boolean().default(false),
  }),
  execute: async ({ path, recursive }) => {
    const directory = resolve(path);

    const entries = await readdir(directory, {
      withFileTypes: true,
      recursive,
    });

    return entries.map((entry) => ({
      name: entry.name,
      path: join(entry.parentPath, entry.name),
      type: entry.isDirectory()
        ? "directory"
        : entry.isSymbolicLink()
          ? "symlink"
          : "file",
    }));
  },
});

export const tools = {
  read_file: readFileTool,
  list_directory: listDirectoryTool,
};
