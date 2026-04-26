import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import fs from 'fs/promises';
import path from 'path';

// Tool 1: mock weather
export const weatherTool = tool(
  async ({ city }) => {
    const mock = {
      london: 'Cloudy, 14°C',
      tokyo: 'Sunny, 28°C',
      calgary: 'Snowing, -5°C',
    };
    const result = mock[city.toLowerCase()];
    return result ?? `No weather data for "${city}". Try: London, Tokyo, Calgary.`;
  },
  {
    name: 'get_weather',
    description: 'Get the current weather for a city. Use when the user asks about weather.',
    schema: z.object({
      city: z.string().describe('The name of the city'),
    }),
  }
);

// Tool 2: calculator
export const calculatorTool = tool(
  async ({ expression }) => {
    try {
      // Safe eval: only allow numbers and operators
      if (!/^[\d\s\+\-\*\/\.\(\)]+$/.test(expression)) {
        return 'Invalid expression. Only numbers and + - * / ( ) are allowed.';
      }
      console.log(`Calculator expression: ${expression}`);
      const result = Function(`"use strict"; return (${expression})`)();
      console.log(`Calculator result: ${result}`);
      return `${expression} = ${result}`;
    } catch {
      return `Could not evaluate: ${expression}`;
    }
  },
  {
    name: 'calculator',
    description: 'Evaluate a mathematical expression. Use for any arithmetic.',
    schema: z.object({
      expression: z.string().describe('A math expression like "42 * 3.14" or "(100 - 32) / 1.8"'),
    }),
  }
);

// Tool 3: file reader (reads from ./docs/ — same folder as your RAG project)
export const fileReaderTool = tool(
  async ({ filename }) => {
    try {
      const safeName = path.basename(filename); // prevent path traversal
      const filePath = path.join('./docs', safeName);
      const content = await fs.readFile(filePath, 'utf-8');
      return content.slice(0, 2000); // cap to avoid overwhelming context
    } catch {
      return `Could not read file "${filename}". Check it exists in ./docs/`;
    }
  },
  {
    name: 'read_file',
    description: 'Read the contents of a markdown file from the docs folder.',
    schema: z.object({
      filename: z.string().describe('Filename to read, e.g. "overview.md"'),
    }),
  }
);

// Tool 4: mock web search
export const webSearchTool = tool(
  async ({ query }) => {
    return [
      `Result 1: ${query} overview and latest developments from a mock tech blog.`,
      `Result 2: ${query} explained with key concepts and examples from a mock encyclopedia.`,
      `Result 3: ${query} practical guide and best practices from a mock tutorial site.`,
    ].join('\n');
  },
  {
    name: 'web_search',
    description: 'Search the web for information about a topic. Returns a list of mock results.',
    schema: z.object({
      query: z.string().describe('Topic to search for on the web'),
    }),
  }
);