import os
import csv
import re
from pathlib import Path
from typing import List, Set
import google.generativeai as genai
from PIL import Image, ImageEnhance, ImageFilter
import logging
from dotenv import load_dotenv
import time
from collections import defaultdict

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pdf_extractor.log'),
        logging.StreamHandler()
    ]
)

class PDFFilenameExtractor:
    def __init__(self, input_folder: str, output_csv: str = "extracted_pdfs.csv"):
        """
        Initialize the PDF filename extractor.
        
        Args:
            input_folder (str): Path to folder containing screenshots
            output_csv (str): Output CSV filename
        """
        self.input_folder = Path(input_folder)
        self.output_csv = output_csv
        self.extracted_filenames: Set[str] = set()
        self.processing_stats = defaultdict(int)
        
        # Configure Gemini API
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Supported image formats
        self.supported_formats = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
        
        logging.info(f"Initialized PDF extractor for folder: {self.input_folder}")

    def enhance_image(self, image_path: Path) -> Image.Image:
        """
        Enhance image quality for better OCR results.
        
        Args:
            image_path (Path): Path to the image file
            
        Returns:
            PIL.Image: Enhanced image
        """
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Enhance contrast and sharpness
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(1.2)
                
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(1.1)
                
                # Apply slight gaussian blur to reduce noise
                img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
                
                return img.copy()
                
        except Exception as e:
            logging.error(f"Error enhancing image {image_path}: {e}")
            # Return original image if enhancement fails
            return Image.open(image_path)

    def extract_text_from_image(self, image_path: Path) -> str:
        """
        Extract text from image using Gemini Vision API.
        
        Args:
            image_path (Path): Path to the image file
            
        Returns:
            str: Extracted text from the image
        """
        try:
            # Enhance image first
            enhanced_img = self.enhance_image(image_path)
            
            # Create a focused prompt for PDF filename extraction
            prompt = """
            Analyze this Windows file explorer screenshot and extract ONLY the PDF filenames.
            
            Instructions:
            1. Look for files that have "Microsoft Edge PDF Document" or similar PDF file type indicators
            2. Extract the complete filename from the "Name" column for each PDF file
            3. Return only the base filename WITHOUT the .pdf extension
            4. One filename per line
            5. Ignore non-PDF files completely
            6. If a filename appears truncated, provide the visible portion
            
            Focus on the red PDF file icons and the filenames in the leftmost "Name" column.
            Return only the filenames, nothing else.
            """
            
            response = self.model.generate_content([prompt, enhanced_img])
            
            if response.text:
                logging.info(f"Successfully extracted text from {image_path.name}")
                return response.text.strip()
            else:
                logging.warning(f"No text extracted from {image_path.name}")
                return ""
                
        except Exception as e:
            logging.error(f"Error extracting text from {image_path}: {e}")
            self.processing_stats['api_errors'] += 1
            return ""

    def validate_pdf_filename(self, filename: str) -> bool:
        """
        Validate if the extracted text looks like a valid PDF filename.
        
        Args:
            filename (str): Potential filename to validate
            
        Returns:
            bool: True if filename appears valid
        """
        if not filename or len(filename.strip()) < 3:
            return False
        
        filename = filename.strip()
        
        # Remove common OCR artifacts and clean up
        filename = re.sub(r'^[^\w\d]+|[^\w\d]+$', '', filename)
        
        # Check for invalid patterns
        invalid_patterns = [
            r'^(name|type|size|date|modified)$',  # Column headers
            r'^\d+\s*(kb|mb|gb)$',  # File sizes
            r'^(microsoft|edge|pdf|document)$',  # Type descriptions
            r'^\d{1,2}[:/]\d{1,2}[:/]\d{2,4}$',  # Dates
            r'^[<>]{2,}$',  # UI elements
            r'^[\s\-_\.]{3,}$',  # Separators only
        ]
        
        for pattern in invalid_patterns:
            if re.match(pattern, filename.lower()):
                return False
        
        # Must contain some alphanumeric characters
        if not re.search(r'[a-zA-Z0-9]', filename):
            return False
        
        # Should not be too long (reasonable filename length)
        if len(filename) > 200:
            return False
            
        return True

    def extract_pdf_filenames_from_text(self, text: str) -> List[str]:
        """
        Extract and validate PDF filenames from OCR text.
        
        Args:
            text (str): Raw OCR text output
            
        Returns:
            List[str]: List of valid PDF filenames
        """
        if not text:
            return []
        
        # Split text into lines and clean each line
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        valid_filenames = []
        
        for line in lines:
            # Clean the line
            cleaned_line = line.strip()
            
            # Remove .pdf extension if present (we'll add it back later)
            if cleaned_line.lower().endswith('.pdf'):
                cleaned_line = cleaned_line[:-4]
            
            # Validate the filename
            if self.validate_pdf_filename(cleaned_line):
                valid_filenames.append(cleaned_line)
                logging.debug(f"Valid PDF filename found: {cleaned_line}")
            else:
                logging.debug(f"Invalid filename rejected: {cleaned_line}")
        
        return valid_filenames

    def process_single_image(self, image_path: Path) -> List[str]:
        """
        Process a single image and extract PDF filenames.
        
        Args:
            image_path (Path): Path to the image file
            
        Returns:
            List[str]: List of extracted PDF filenames
        """
        logging.info(f"Processing image: {image_path.name}")
        
        # Extract text using Gemini API
        extracted_text = self.extract_text_from_image(image_path)
        
        if not extracted_text:
            self.processing_stats['no_text_extracted'] += 1
            return []
        
        # Extract PDF filenames from the text
        pdf_filenames = self.extract_pdf_filenames_from_text(extracted_text)
        
        if pdf_filenames:
            logging.info(f"Found {len(pdf_filenames)} PDF filenames in {image_path.name}")
            self.processing_stats['successful_extractions'] += 1
        else:
            logging.info(f"No PDF filenames found in {image_path.name}")
            self.processing_stats['no_pdfs_found'] += 1
        
        return pdf_filenames

    def get_image_files(self) -> List[Path]:
        """
        Get all supported image files from the input folder.
        
        Returns:
            List[Path]: List of image file paths
        """
        image_files = []
        
        if not self.input_folder.exists():
            raise FileNotFoundError(f"Input folder not found: {self.input_folder}")
        
        for file_path in self.input_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                image_files.append(file_path)
        
        if not image_files:
            raise ValueError(f"No supported image files found in {self.input_folder}")
        
        logging.info(f"Found {len(image_files)} image files to process")
        return sorted(image_files)

    def save_to_csv(self):
        """Save extracted PDF filenames to CSV file."""
        if not self.extracted_filenames:
            logging.warning("No PDF filenames extracted. CSV will be empty.")
        
        # Convert set to sorted list and add .pdf extension
        pdf_files_with_extension = [f"{filename}.pdf" for filename in sorted(self.extracted_filenames)]
        
        with open(self.output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['filename'])  # Header
            
            for filename in pdf_files_with_extension:
                writer.writerow([filename])
        
        logging.info(f"Saved {len(pdf_files_with_extension)} unique PDF filenames to {self.output_csv}")

    def print_statistics(self):
        """Print processing statistics."""
        print("\n" + "="*50)
        print("PROCESSING STATISTICS")
        print("="*50)
        print(f"Total images processed: {sum(self.processing_stats.values())}")
        print(f"Successful extractions: {self.processing_stats['successful_extractions']}")
        print(f"No text extracted: {self.processing_stats['no_text_extracted']}")
        print(f"No PDFs found: {self.processing_stats['no_pdfs_found']}")
        print(f"API errors: {self.processing_stats['api_errors']}")
        print(f"Total unique PDF filenames: {len(self.extracted_filenames)}")
        print("="*50)

    def process_all_images(self):
        """
        Process all images in the input folder and extract PDF filenames.
        """
        try:
            # Get all image files
            image_files = self.get_image_files()
            
            logging.info(f"Starting processing of {len(image_files)} images")
            
            for i, image_path in enumerate(image_files, 1):
                try:
                    logging.info(f"Processing image {i}/{len(image_files)}: {image_path.name}")
                    
                    # Process the image
                    pdf_filenames = self.process_single_image(image_path)
                    
                    # Add to our set (automatically handles duplicates)
                    for filename in pdf_filenames:
                        self.extracted_filenames.add(filename)
                    
                    # Add a small delay to avoid hitting API rate limits
                    time.sleep(1)
                    
                except Exception as e:
                    logging.error(f"Error processing {image_path.name}: {e}")
                    self.processing_stats['api_errors'] += 1
                    continue
            
            # Save results to CSV
            self.save_to_csv()
            
            # Print statistics
            self.print_statistics()
            
            logging.info("Processing completed successfully!")
            
        except Exception as e:
            logging.error(f"Error during processing: {e}")
            raise


def main():
    """Main function to run the PDF filename extractor."""
    
    # Configuration
    INPUT_FOLDER = "input_screenshots"  # Change this to your input folder path
    OUTPUT_CSV = "extracted_pdfs.csv"
    
    try:
        # Create extractor instance
        extractor = PDFFilenameExtractor(INPUT_FOLDER, OUTPUT_CSV)
        
        # Process all images
        extractor.process_all_images()
        
        print(f"\n✅ Processing complete! Check '{OUTPUT_CSV}' for results.")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        logging.error(f"Application error: {e}")


if __name__ == "__main__":
    main()