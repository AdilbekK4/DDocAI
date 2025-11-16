"""
Test script for Document Intelligence Service.
Usage: python test_client.py [path_to_file.png]
"""
import sys
import requests
import json
import base64
from pathlib import Path

def test_health():
    """Test health endpoint"""
    print("=" * 50)
    print("1. Testing health endpoint...")
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        result = response.json()
        print(f"✅ Health check: {result['status']}")
        return True
    except requests.exceptions.ConnectionError:
        print("❌ Server not running! Start with: uvicorn app.main:app --reload --port 8000")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_upload(file_path: str):
    """Test file upload and processing"""
    print("\n" + "=" * 50)
    print(f"2. Uploading file: {file_path}")
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (Path(file_path).name, f, "image/png")}
            response = requests.post("http://localhost:8000/upload", files=files, timeout=60)
        
        if response.status_code != 200:
            print(f"❌ Server error: {response.status_code}")
            print(response.text)
            return
        
        result = response.json()
        print(f"✅ Successfully processed!")
        print(f"\n📄 Pages found: {len(result['pages'])}")
        
        for page in result['pages']:
            print(f"\n  Page {page['page_index']}: {page['width']}x{page['height']} pixels")
            print(f"  Objects found: {len(page['objects'])}")
            
            if not page['objects']:
                print("  ⚠️  No objects found")
            else:
                for obj in page['objects']:
                    bbox = obj['bbox']
                    conf = obj.get('confidence', 'N/A')
                    print(f"    • {obj['type'].upper()}: bbox=({bbox['x1']}, {bbox['y1']}, {bbox['x2']}, {bbox['y2']}), confidence={conf}")
                    if obj.get('data'):
                        for key, value in obj['data'].items():
                            if key == 'text':
                                print(f"      Text: {value[:100]}...")
                            elif key == 'html':
                                print(f"      Table HTML (length: {len(value)} chars)")
            
            # Save annotated image
            img_data = base64.b64decode(page['annotated_image_b64'])
            output_file = f"annotated_page_{page['page_index']}.png"
            with open(output_file, "wb") as img_file:
                img_file.write(img_data)
            print(f"  💾 Saved annotated image: {output_file}")
        
        # Save full JSON response
        json_file = "response.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Full JSON response saved: {json_file}")
        
    except requests.exceptions.Timeout:
        print("❌ Timeout processing file (file may be too large)")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("\n🚀 Testing Document Intelligence Service\n")
    
    # Test health
    if not test_health():
        sys.exit(1)
    
    # Test file upload
    if len(sys.argv) > 1:
        test_upload(sys.argv[1])
    else:
        print("\n" + "=" * 50)
        print("⚠️  No file specified")
        print("Usage: python test_client.py <path_to_file>")
        print("\nExamples:")
        print("  python test_client.py test_image.png")
        print("  python test_client.py document.pdf")

