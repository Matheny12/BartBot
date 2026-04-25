import { useState } from 'react';

function App() {
  const [prompt, setPrompt] = useState('');
  const [response, setResponse] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const handleGenerate = async () => {
    if (!prompt) return;
    setIsLoading(true);

    try {
      // Send the prompt to the Python backend
      const res = await fetch('http://localhost:8000/api/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ prompt: prompt, max_tokens: 100 }),
      });

      const data = await res.json();
      setResponse(data.response);
    } catch (error) {
      console.error("Error connecting to backend:", error);
      setResponse("Failed to connect to the LLM.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: '600px', margin: '50px auto', fontFamily: 'sans-serif' }}>
      <h1>My Custom LLM</h1>
      
      <textarea 
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Ask the model something..."
        rows="4"
        style={{ width: '100%', marginBottom: '10px', padding: '10px' }}
      />
      
      <button 
        onClick={handleGenerate} 
        disabled={isLoading}
        style={{ padding: '10px 20px', cursor: 'pointer' }}
      >
        {isLoading ? 'Thinking...' : 'Generate'}
      </button>

      {response && (
        <div style={{ marginTop: '20px', padding: '15px', backgroundColor: '#f4f4f4', borderRadius: '5px' }}>
          <strong>Response:</strong>
          <p>{response}</p>
        </div>
      )}
    </div>
  );
}

export default App;
