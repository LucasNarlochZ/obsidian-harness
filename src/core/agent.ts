import type {
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
} from "openai/resources";
import type { LLMProvider, Message } from "../providers/interfaces.js";
import type { ToolRegistry } from "./tools/tool.js";
import type { ChatCompletionMessageCustomToolCall } from "openai/resources.js";
import z from "zod";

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

    const toolsInput: ChatCompletionTool[] = Object.values(this.tools).map(
      (tool) => ({
        type: "function",
        function: {
          name: tool.name,
          description: tool.description,
          parameters: z.toJSONSchema(tool.parameters),
        },
      }),
    );

    this.messages.push({ role: "user", content: message });
    while (toolCallsCount < 5) {
      const response = await this.provider.generate(this.messages, toolsInput);

      if (response.toolCalls.length) {
        const result = await Promise.all(
          response.toolCalls.map(
            async (toolCall: ChatCompletionMessageToolCall) => {
              if (toolCall.type !== "function") {
                throw new Error(`Unsupported tool call type: ${toolCall.type}`);
              }
              const name = toolCall.function.name;

              const args: unknown = JSON.parse(toolCall.function.arguments);
              console.log(
                `Executando tool: ${name}, args: ${JSON.stringify(args)}`,
              );

              const tool = this.tools[toolCall.function.name];

              if (!tool) {
                throw new Error("Tool not found");
              }

              const output = await tool.execute(args);

              this.messages.push({
                role: "tool",
                tool_call_id: toolCall.id,
                content: JSON.stringify(output),
              });
            },
          ),
        );

        toolCallsCount++;
        continue;
      }

      return response.content;
    }
  }
}
