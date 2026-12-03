import { OpenAICompatibleProvider } from "./providers/openrouter.provider.js";
import { Agent } from "./core/agent.js";
import { tools } from "./core/tools/tool.js";

const provider = new OpenAICompatibleProvider(
  process.env["OPENROUTER_API_KEY"] ?? "",
  "openrouter/free",
  "https://openrouter.ai/api/v1",
);

import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";

const rl = createInterface({
  input: stdin,
  output: stdout,
});

const agent = new Agent(provider, tools);

while (true) {
  const input = await rl.question("You: ");

  if (input == "exit") {
    break;
  }
  const response = await agent.sendMessage(input);
  console.log(response);
}
