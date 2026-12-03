import type { LLMProvider, Message } from "../providers/interfaces.js";
import type { ToolRegistry } from "./tools/tool.js";

export class Agent {
  private readonly provider;
  private readonly tools: ToolRegistry;

  private messages: Message[];

  constructor(provider: any, tools: ToolRegistry) {
    this.provider = provider;
    this.tools = tools;
    this.messages = [
      {
        role: "system",
        content: "You are an Obsidian assistant.",
      },
    ];
  }

  async sendMessage(message: string) {
    let toolCallsCount = 0;

    const toolsInput = Object.values(this.tools).map((tool) => ({
      type: "function" as const,
      function: {
        name: tool.name,
        description: tool.description,
        parameters: {
          type: "object",
          properties: {},
          required: [],
          additionalProperties: false,
        },
      },
    }));

    this.messages.push({ role: "user", content: message });
    while (toolCallsCount < 5) {
      const response = await this.provider.generate(this.messages, toolsInput);

      if (response.toolCalls.length) {
        const name = response.toolCalls[0].function.name;

        const output = await this.tools[name]?.execute();

        this.messages.push({
          role: "tool",
          tool_call_id: response.toolCalls[0].id,
          content: JSON.stringify(output),
        });
        toolCallsCount++;
        continue;
      }

      return response.content;
    }
  }
}
