async function loadJsonData() {
    try {
      const response = await fetch('path/to/your/file.json');
  
      if (!response.ok) {
        throw new Error("HTTP error! status:", ${response.status});
      }
  
      const data = await response.json();
  
      // Work with your JSON data here
      console.log(data);
      return data;
    } catch (error) {
      console.error('Error loading JSON:', error);
      throw error; // Re-throw if you want calling code to handle it
    }
  }