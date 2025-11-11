from bpe_tokenizer import HindiBPETokenizer

class TokenizerInference:
    def __init__(self, tokenizer_path="hindi_bpe_tokenizer.pkl"):
        """Load pre-trained tokenizer"""
        print(f"Loading tokenizer from {tokenizer_path}...")
        self.tokenizer = HindiBPETokenizer.load(tokenizer_path)
        
        print(f"Tokenizer loaded!")
        print(f"Vocabulary size: {len(self.tokenizer.vocab)}")
        print(f"Compression ratio on training: {self.tokenizer.initial_length / self.tokenizer.final_length:.2f}X\n")
    
    def tokenize(self, text):
        """Convert text to token IDs"""
        return self.tokenizer.tokenize(text)
    
    def analyze_text(self, text):
        """Analyze text and show detailed tokenization"""
        print("="*70)
        print(f"TEXT: {text}")
        print("="*70)
        
        token_ids = self.tokenize(text)
        original_bytes = len(bytes(text, "utf-8"))
        num_tokens = len(token_ids)
        compression = original_bytes / num_tokens if num_tokens > 0 else 0
        
        print(f"\nMETRICS:")
        print(f"  Original bytes:   {original_bytes}")
        print(f"  Token count:      {num_tokens}")
        print(f"  Compression:      {compression:.2f}X")
        
        print(f"\nTOKEN BREAKDOWN:")
        print(f"{'#':<4} {'ID':<8} {'String':<20} {'Bytes':<30}")
        print("-"*70)
        
        for i, token_id in enumerate(token_ids):
            token_string = self.tokenizer.get_token_string(token_id)
            token_bytes = list(self.tokenizer.vocab[token_id])
            
            if token_string == '\n':
                display_string = '<NEWLINE>'
            elif token_string == ' ':
                display_string = '<SPACE>'
            elif len(token_string) > 18:
                display_string = token_string[:15] + "..."
            else:
                display_string = token_string
            
            bytes_str = str(token_bytes)
            if len(bytes_str) > 28:
                bytes_str = bytes_str[:25] + "..."
            
            print(f"{i:<4} {token_id:<8} {display_string:<20} {bytes_str:<30}")
        
        reconstructed = self.tokenizer.detokenize(token_ids)
        match = "✓" if reconstructed == text else "✗"
        print(f"\nRECONSTRUCTED: {reconstructed}")
        print(f"MATCH: {match}")
        print("="*70 + "\n")


if __name__ == "__main__":
    inference = TokenizerInference("hindi_bpe_tokenizer.pkl")
    
    test_sentences = [
        "नमस्ते भारत!",
        "मैं दिल्ली में रहता हूँ।",
        "भारत की राजधानी नई दिल्ली है।",
    ]
    
    for text in test_sentences:
        inference.analyze_text(text)
    
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)
    print("Enter Hindi text to tokenize (or 'quit' to exit):\n")
    
    while True:
        try:
            user_input = input("> ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if user_input.strip():
                inference.analyze_text(user_input)
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
