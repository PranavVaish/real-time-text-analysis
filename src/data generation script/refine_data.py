import re
import unicodedata
import ftfy

def clean_for_semantics(text: str) -> str:
    """
    Cleans raw text to preserve ONLY the semantic meaning / intent.
    Removes structural noise like URLs, HTML tags, @mentions, etc.
    """
    if not isinstance(text, str):
        return ""
        
    # 0. Fix broken unicode/mojibake using ftfy
    text = ftfy.fix_text(text)
    
    # 1. Normalize unicode
    text = unicodedata.normalize("NFKC", text)
    
    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    
    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    
    # 4. Remove User Mentions (e.g. @user)
    text = re.sub(r"@\w+", "", text)
    
    # 5. Remove '#' from hashtags, but keep the word (e.g. #awesome -> awesome)
    text = re.sub(r"#(?=\w+)", "", text)
    
    # 6. Reduce elongated punctuation (e.g., "!!!" -> "!", "??" -> "?")
    text = re.sub(r"([!?.]){2,}", r"\1", text)
    
    # 7. Collapse all extra whitespace, tabs, and newlines into a single space
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

if __name__ == "__main__":
    # Quick test
    sample = "Check out this link http://example.com !!! @JohnDoe this is #awesome   <br>  "
    print(f"Original: '{sample}'")
    print(f"Refined : '{clean_for_semantics(sample)}'")
