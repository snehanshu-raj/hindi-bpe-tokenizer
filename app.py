import gradio as gr
from bpe_tokenizer import HindiBPETokenizer
import pandas as pd

print("Loading tokenizer...")
tokenizer = HindiBPETokenizer.load("hindi_bpe_tokenizer.pkl")
print(f"Tokenizer loaded with {len(tokenizer.vocab)} tokens")


def tokenize_text(text):
    """Tokenize input text and return detailed breakdown"""
    if not text.strip():
        return "Please enter some Hindi text!", "", ""
    
    try:
        token_ids = tokenizer.tokenize(text)
        
        original_bytes = len(bytes(text, "utf-8"))
        num_tokens = len(token_ids)
        compression = original_bytes / num_tokens if num_tokens > 0 else 0
        
        metrics = f"""
        📊 **Tokenization Metrics**
        
        - **Original Text Length**: {len(text)} characters
        - **Original Bytes**: {original_bytes} bytes
        - **Token Count**: {num_tokens} tokens
        - **Compression Ratio**: {compression:.2f}X
        - **Average Bytes/Token**: {compression:.2f}
        """
        
        # Create token breakdown table
        tokens_data = []
        for i, token_id in enumerate(token_ids):
            token_string = tokenizer.get_token_string(token_id)
            token_bytes = list(tokenizer.vocab[token_id])
            
            if token_string == '\n':
                display_string = '⏎ (NEWLINE)'
            elif token_string == ' ':
                display_string = '␣ (SPACE)'
            elif token_string == '\t':
                display_string = '⇥ (TAB)'
            elif len(token_string) > 20:
                display_string = token_string[:17] + "..."
            else:
                display_string = token_string
            
            tokens_data.append({
                'Position': i,
                'Token ID': token_id,
                'Token String': display_string,
                'Bytes': str(token_bytes)[:50]
            })
        
        df = pd.DataFrame(tokens_data)
        
        token_ids_str = f"**Token IDs**: {token_ids}"
        
        return metrics, df, token_ids_str
        
    except Exception as e:
        return f"Error: {str(e)}", "", ""


examples = [
    ["नमस्ते"],
    ["भारत की राजधानी नई दिल्ली है।"],
    ["मैं दिल्ली में रहता हूँ।"],
    ["राम और सीता वन में गए।"],
    ["यह एक परीक्षण वाक्य है।"],
    ["हम तुम चलें राम के पास।"],
    ["अमर लोक नाराँइन बसे।"],
]

with gr.Blocks(title="Hindi BPE Tokenizer", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # Hindi BPE Tokenizer
    
    Byte-Pair Encoding (BPE) tokenizer trained on Hindi text.
    
    **Vocabulary Size**: 5,000+ tokens  
    **Training Compression**: 7.70X  
    **Language**: Hindi (Devanagari script)
    
    Enter Hindi text below to see how it gets tokenized!
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Hindi Text Input",
                placeholder="नमस्ते भारत! अपना हिंदी पाठ यहाँ लिखें...",
                lines=5,
                value="नमस्ते भारत!"
            )
            
            submit_btn = gr.Button("🔍 Tokenize", variant="primary", size="lg")
            
            gr.Markdown("### 📝 Example Texts")
            gr.Examples(
                examples=examples,
                inputs=input_text,
                label="Click to try these examples:"
            )
        
        with gr.Column(scale=2):
            metrics_output = gr.Markdown(label="Metrics")
            
            token_ids_output = gr.Markdown(label="Token IDs")
            
            tokens_table = gr.Dataframe(
                label="Token Breakdown",
                headers=["Position", "Token ID", "Token String", "Bytes"],
                datatype=["number", "number", "str", "str"],
                row_count=10,
                col_count=(4, "fixed")
            )
    
    gr.Markdown("""
    ---
    ### ℹ️ How It Works
    
    1. **Input**: Enter Hindi text in Devanagari script
    2. **Tokenization**: The BPE algorithm breaks text into learned subword units
    3. **Output**: See token IDs, strings, and byte representations
    
    **Key Features**:
    - Trained on 1.4M bytes of Hindi text
    - 5,000+ token vocabulary
    - 7.70X compression ratio
    - Handles all Devanagari characters and punctuation
    
    """)
    
    # Connect button to function
    submit_btn.click(
        fn=tokenize_text,
        inputs=input_text,
        outputs=[metrics_output, tokens_table, token_ids_output]
    )
    
    # Also trigger on Enter key
    input_text.submit(
        fn=tokenize_text,
        inputs=input_text,
        outputs=[metrics_output, tokens_table, token_ids_output]
    )

# Launch
if __name__ == "__main__":
    demo.launch()
