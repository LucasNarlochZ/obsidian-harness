import { exec } from "node:child_process";
import { promisify } from "node:util";

export interface Tool {
  name: string;
  description: string;
  execute: () => Promise<string>;
}

export type ToolRegistry = Record<string, Tool>;

export const tools: ToolRegistry = {
  list_files: {
    name: "list_files",
    description: "Lists the current directory files",
    execute: async () => {
      const execAsync = promisify(exec);

      const { stdout, stderr } = await execAsync("ls");

      return stdout;
    },
  },
};
