import re
from itertools import pairwise, chain
from collections import Counter
from tqdm import tqdm

def regex_tokenize(text):
    pattern = r'[\u0900-\u097F]+|\d+|[।॥,!?\-;:()\'"\"]+|\s+'
    return re.findall(pattern, text)


class HindiBPETokenizer:
    def __init__(self, training_text: str, vocab_size: int = 5000):        
        print("Step 1: Regex Pre-tokenization...")
        pre_tokens = regex_tokenize(training_text)
        print(f"  → {len(pre_tokens)} pre-tokens extracted")
        
        print("Step 2: Converting to UTF-8 bytes...")
        byte_seq = []
        for token in pre_tokens:
            token_bytes = list(bytes(token, "utf-8"))
            byte_seq.extend(token_bytes)
        
        token_seq = byte_seq.copy()
        self.initial_length = len(byte_seq)
        print(f"  → {len(byte_seq)} total bytes")
        
        print("Step 3: Initializing vocabulary...")
        self.vocab = [(i,) for i in range(256)]
        print(f"  → 256 base tokens (0-255)")
        
        print(f"Step 4: Training BPE (target vocab size: {vocab_size})...\n")
        
        for i in tqdm(range(256, vocab_size), desc="BPE Training", unit=" tokens"):
            pair_counts = Counter(pairwise(token_seq))
            
            if not pair_counts:
                print(f"\nEarly stop at vocab size: {i}")
                break
            
            most_common_pair = pair_counts.most_common(1)[0][0]
            new_token = self.vocab[most_common_pair[0]] + self.vocab[most_common_pair[1]]
            self.vocab.append(new_token)
            
            token_seq = self._replace_pair(token_seq, most_common_pair, i)
            
            if (i - 256) % 500 == 0 and i > 256:
                compression = self.initial_length / len(token_seq)
                print(f"  Vocab: {i} | Tokens: {len(token_seq)} | Compression: {compression:.2f}X")
        
        self.final_length = len(token_seq)
        final_compression = self.initial_length / self.final_length
        
        print(f"\n{'='*60}")
        print("TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Final vocab size: {len(self.vocab)}")
        print(f"Original bytes: {self.initial_length}")
        print(f"Final tokens: {self.final_length}")
        print(f"Compression ratio: {final_compression:.2f}X")
        print(f"{'='*60}\n")
    
    def _replace_pair(self, token_seq, pair, new_id):
        """Replace all occurrences of a pair with new token ID"""
        result = []
        i = 0
        while i < len(token_seq):
            if (i < len(token_seq) - 1 and 
                token_seq[i] == pair[0] and 
                token_seq[i + 1] == pair[1]):
                result.append(new_id)
                i += 2
            else:
                result.append(token_seq[i])
                i += 1
        return result
    
    def tokenize(self, text: str):
        """Convert text to token IDs using greedy longest-match"""
        byte_seq = list(bytes(text, "utf-8"))
        token_seq = []
        
        i = 0
        while i < len(byte_seq):
            longest_match_id = None
            longest_match_len = 0
            
            for token_id, token_bytes in enumerate(self.vocab):
                token_len = len(token_bytes)
                if (i + token_len <= len(byte_seq) and 
                    tuple(byte_seq[i:i + token_len]) == token_bytes):
                    if token_len > longest_match_len:
                        longest_match_id = token_id
                        longest_match_len = token_len
            
            if longest_match_id is not None:
                token_seq.append(longest_match_id)
                i += longest_match_len
            else:
                raise ValueError(f"No token found for byte {byte_seq[i]}")
        
        return token_seq
    
    def detokenize(self, token_seq):
        """Convert token IDs back to text"""
        byte_seq = list(chain.from_iterable(self.vocab[tid] for tid in token_seq))
        return bytes(byte_seq).decode("utf-8")
    
    def get_token_string(self, token_id):
        """Get the string representation of a single token"""
        if token_id >= len(self.vocab):
            return f"<UNKNOWN:{token_id}>"
        
        token_bytes = self.vocab[token_id]
        
        try:
            decoded = bytes(token_bytes).decode('utf-8', errors='ignore')
            
            if not decoded:
                hex_str = ''.join(f'{b:02x}' for b in token_bytes[:3])
                if len(token_bytes) > 3:
                    return f"<0x{hex_str}...>"
                return f"<0x{hex_str}>"
            
            if decoded == '\n':
                return '⏎ (newline)'
            elif decoded == ' ':
                return '␣ (space)'
            elif decoded == '\t':
                return '⇥ (tab)'
            
            # Return decoded string
            return decoded
            
        except Exception:
            hex_str = ''.join(f'{b:02x}' for b in token_bytes[:3])
            if len(token_bytes) > 3:
                return f"<0x{hex_str}...>"
            return f"<0x{hex_str}>"

    
    def get_tokens_with_strings(self, text: str):
        """Get both token IDs and their string representations"""
        token_ids = self.tokenize(text)
        tokens_data = []
        
        for token_id in token_ids:
            token_string = self.get_token_string(token_id)
            tokens_data.append({
                'id': token_id,
                'string': token_string,
                'bytes': self.vocab[token_id]
            })
        
        return tokens_data
    
    def display_tokens(self, text: str):
        """Display tokens in a readable format"""
        tokens_data = self.get_tokens_with_strings(text)
        
        print(f"Text: {text}")
        print(f"Total tokens: {len(tokens_data)}\n")
        print(f"{'ID':<6} {'String':<15} {'Bytes':<30}")
        print("-" * 55)
        
        for data in tokens_data:
            token_id = data['id']
            token_string = data['string']
            token_bytes = list(data['bytes'])
            
            if len(token_string) > 13:
                display_string = token_string[:10] + "..."
            else:
                display_string = token_string
            
            print(f"{token_id:<6} {display_string:<15} {str(token_bytes):<30}")
        
        print(f"\nReconstructed: {self.detokenize([d['id'] for d in tokens_data])}")
    
    def compression_ratio(self, text: str):
        """Calculate compression ratio for text"""
        original = len(bytes(text, "utf-8"))
        tokens = len(self.tokenize(text))
        return original / tokens if tokens > 0 else 0
    
    def save(self, filepath: str):
        """Save tokenizer to file"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"✓ Tokenizer saved to {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Load tokenizer from file"""
        import pickle
        with open(filepath, 'rb') as f:
            tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {filepath}")
        return tokenizer
