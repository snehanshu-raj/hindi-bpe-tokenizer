from bpe_tokenizer import HindiBPETokenizer

if __name__ == "__main__":
    with open("hindi.txt", "r", encoding="utf-8") as f:
        hindi_text = f.read()
    
    print("="*60)
    print("TRAINING HINDI BPE TOKENIZER")
    print("="*60 + "\n")
    
    tokenizer = HindiBPETokenizer(hindi_text, vocab_size=5256)
    
    print("="*60)
    print("TESTING")
    print("="*60 + "\n")
    
    test_texts = [
        "नमस्ते भारत!",
        "मैं दिल्ली में रहता हूँ।",
    ]
    
    for text in test_texts:
        tokenizer.display_tokens(text)
        print()
    
    tokenizer.save("hindi_bpe_tokenizer.pkl")
