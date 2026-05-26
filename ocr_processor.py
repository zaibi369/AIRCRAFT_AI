import os
import easyocr
from PIL import Image

def split_and_convert_to_text(image_folder, output_text_file):
    print("🧠 Loading the Offline OCR Engine...")
    reader = easyocr.Reader(['en'])
    
    # Grab all raw images from your folder
    raw_images = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    raw_images.sort()
    
    print(f"📸 Found {len(raw_images)} spread layouts. Splitting into individual pages...")
    
    # Initialize the master text file
    with open(output_text_file, "w", encoding="utf-8") as f:
        f.write("=== COLIN JEANS COMBAT AIRCRAFT BOOK ===\n\n")

    page_counter = 1

    for img_name in raw_images:
        img_path = os.path.join(image_folder, img_name)
        
        try:
            # 1. Open the raw double-page image
            full_img = Image.open(img_path)
            width, height = full_img.size
            midpoint = width // 2
            
            # 2. Crop the image vertically down the center
            left_page = full_img.crop((0, 0, midpoint, height))
            right_page = full_img.crop((midpoint, 0, width, height))
            
            # Temporary paths to hold individual sliced pages
            left_path = "temp_left.jpg"
            right_path = "temp_right.jpg"
            
            left_page.save(left_path)
            right_page.save(right_path)
            
            # 3. Process the left page segment
            print(f"📄 Extracting text: Page {page_counter} (Left side of {img_name})...")
            left_result = reader.readtext(left_path, detail=0)
            left_text = "\n".join(str(item) for item in left_result)
            
            # 4. Process the right page segment
            print(f"📄 Extracting text: Page {page_counter + 1} (Right side of {img_name})...")
            right_result = reader.readtext(right_path, detail=0)
            right_text = "\n".join(str(item) for item in right_result)
            
            # 5. Append both structured text components sequentially to the output document
            with open(output_text_file, "a", encoding="utf-8") as f:
                f.write(f"--- PAGE {page_counter} ---\n{left_text}\n\n")
                f.write(f"--- PAGE {page_counter + 1} ---\n{right_text}\n\n")
            
            page_counter += 2
            
            # Clean up temporary disk files
            os.remove(left_path)
            os.remove(right_path)
            
        except Exception as e:
            print(f"❌ Error processing {img_name}: {e}")

    print(f"🎉 Complete! Perfectly ordered book text saved to: {output_text_file}")

if __name__ == "__main__":
    TARGET_FOLDER = "./book_images"
    OUTPUT_FILE = "extracted_book_text.txt"
    split_and_convert_to_text(TARGET_FOLDER, OUTPUT_FILE)
