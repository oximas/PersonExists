import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from PeopleCounter import PeopleCounter
import os
URL = 0
class CameraApp:
    def __init__(self, root):
        self.root = root
        self.root.title("People Detection Camera")
        self.root.geometry("900x700")
        self.root.configure(bg="#2c3e50")
        
        self.current_image = None
        self.display_image = None
        self.people_rects = None
        self.stable_frame = None
        
        # Title Label
        title_label = tk.Label(
            root,
            text="People Detection System",
            font=("Helvetica", 20, "bold"),
            bg="#2c3e50",
            fg="white",
            pady=20
        )
        title_label.pack()
        
        # Button Frame
        button_frame = tk.Frame(root, bg="#2c3e50")
        button_frame.pack(pady=10)
        
        # Capture Button
        self.capture_btn = tk.Button(
            button_frame,
            text="Capture and Detect People",
            command=self.capture_and_display,
            font=("Helvetica", 12, "bold"),
            bg="#3498db",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2"
        )
        self.capture_btn.grid(row=0, column=0, padx=10)
        
        # Save Button
        self.save_btn = tk.Button(
            button_frame,
            text="Save Image",
            command=self.save_image,
            font=("Helvetica", 12, "bold"),
            bg="#27ae60",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.save_btn.grid(row=0, column=1, padx=10)
        
        # Save Faces Button
        self.save_faces_btn = tk.Button(
            button_frame,
            text="Save Faces",
            command=self.save_faces,
            font=("Helvetica", 12, "bold"),
            bg="#e67e22",
            fg="white",
            padx=20,
            pady=10,
            relief=tk.RAISED,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.save_faces_btn.grid(row=0, column=2, padx=10)
        self.count_label = tk.Label(
            root,
            text="People Count: 0",
            font=("Helvetica", 16, "bold"),
            bg="#2c3e50",
            fg="#95a5a6",
            pady=10
        )
        self.count_label.pack(pady=10)

        # Image Display Frame
        self.image_frame = tk.Frame(root, bg="#34495e", relief=tk.SUNKEN, bd=2)
        self.image_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        # Image Label
        self.image_label = tk.Label(
            self.image_frame,
            text="No image captured yet",
            font=("Helvetica", 14),
            bg="#34495e",
            fg="#95a5a6"
        )
        self.image_label.pack(expand=True)
        
        # Status Label
        self.status_label = tk.Label(
            root,
            text="Ready",
            font=("Helvetica", 10),
            bg="#2c3e50",
            fg="#95a5a6",
            pady=10
        )
        self.status_label.pack()
    
    def get_person_name(self, image):
        """
        Black box function to get person's name from image.
        Replace this with your actual face recognition implementation.
        """
        # Placeholder implementation
        return "Unknown Person"
    
    def capture_and_display(self):
        """Capture image and display it"""
        try:
            self.status_label.config(text="Capturing image...", fg="#3498db")
            self.root.update()
            
            # Call the capture_image function
            counter = PeopleCounter(url=URL)
            captured_img, count, rects, _ = counter.capture_and_count()
            captured_img = counter.label_faces_in_image(captured_img,rects)

            if captured_img is None:
                messagebox.showerror("Error", "Failed to capture image")
                self.status_label.config(text="Capture failed", fg="#e74c3c")
                return
            
            # Store the stable frame and rects for later use
            self.stable_frame = captured_img.copy()
            self.people_rects = rects
            
            # Convert to PIL Image if it's a numpy array
            if isinstance(captured_img, np.ndarray):
                # Convert BGR to RGB if it's an OpenCV image
                if len(captured_img.shape) == 3 and captured_img.shape[2] == 3:
                    captured_img = cv2.cvtColor(captured_img, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(captured_img)
            else:
                self.current_image = captured_img
            
            # Display the image
            self.display_current_image()
            
            # Enable save buttons
            self.save_btn.config(state=tk.NORMAL)
            if count > 0:
                self.save_faces_btn.config(state=tk.NORMAL)
            else:
                self.save_faces_btn.config(state=tk.DISABLED)
            
            self.status_label.config(text=f"Image captured successfully - {count} people detected", fg="#27ae60")

            # Update count label
            count_color = "#27ae60" if count > 0 else "#e74c3c"
            self.count_label.config(text=f"People Count: {count}", fg=count_color)

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            self.status_label.config(text="Error occurred", fg="#e74c3c")
    
    def display_current_image(self):
        """Display the current image in the GUI"""
        if self.current_image is None:
            return
        
        # Get the frame size
        frame_width = self.image_frame.winfo_width()
        frame_height = self.image_frame.winfo_height()
        
        # Use minimum dimensions if frame hasn't been rendered yet
        if frame_width <= 1:
            frame_width = 760
        if frame_height <= 1:
            frame_height = 450
        
        # Resize image to fit the frame while maintaining aspect ratio
        img_copy = self.current_image.copy()
        img_copy.thumbnail((frame_width - 20, frame_height - 20), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        self.display_image = ImageTk.PhotoImage(img_copy)
        
        # Update label
        self.image_label.config(image=self.display_image, text="")
    
    def save_image(self):
        """Save the captured image to a file"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "No image to save")
            return
        
        try:
            # Open file dialog
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[
                    ("PNG files", "*.png"),
                    ("JPEG files", "*.jpg"),
                    ("All files", "*.*")
                ],
                title="Save Image As"
            )
            
            if file_path:
                # Save the image
                self.current_image.save(file_path)
                messagebox.showinfo("Success", f"Image saved successfully to:\n{file_path}")
                self.status_label.config(text=f"Image saved: {file_path.split('/')[-1]}", fg="#27ae60")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image: {str(e)}")
            self.status_label.config(text="Save failed", fg="#e74c3c")
    
    def save_faces(self):
        """Extract and save individual face images with names"""
        if self.stable_frame is None or self.people_rects is None:
            messagebox.showwarning("Warning", "No faces to save. Please capture an image first.")
            return
        
        if len(self.people_rects) == 0:
            messagebox.showwarning("Warning", "No people detected in the image.")
            return
        
        try:
            # Ask user to select a directory
            directory = filedialog.askdirectory(
                title="Select Directory to Save Faces"
            )
            
            if not directory:
                return
            
            self.status_label.config(text="Extracting and saving faces...", fg="#3498db")
            self.root.update()
            
            # Create PeopleCounter instance
            counter = PeopleCounter()
            
            # Extract people images
            people_images = counter.get_people_images_as_list(self.stable_frame, self.people_rects)
            
            # Add names to images
            labeled_images = counter.add_names_to_images(people_images)
            
            # Save each face image
            saved_count = 0
            for i, labeled_img in enumerate(labeled_images):
                # Convert BGR to RGB for PIL
                labeled_img_rgb = cv2.cvtColor(labeled_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(labeled_img_rgb)
                
                # Create filename
                filename = f"person_{i+1}.png"
                filepath = os.path.join(directory, filename)
                
                # Save the image
                pil_img.save(filepath)
                saved_count += 1
                print(f"Saved: {filepath}")
            
            messagebox.showinfo(
                "Success", 
                f"Successfully saved {saved_count} face images to:\n{directory}"
            )
            self.status_label.config(
                text=f"Saved {saved_count} faces to {os.path.basename(directory)}", 
                fg="#27ae60"
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save faces: {str(e)}")
            self.status_label.config(text="Save faces failed", fg="#e74c3c")

def main():
    root = tk.Tk()
    app = CameraApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()