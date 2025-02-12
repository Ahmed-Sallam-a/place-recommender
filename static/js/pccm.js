function sendMessage() {
    const chatDisplay = document.getElementById("chatDisplay");
    const chatInput = document.getElementById("chatInput");
    const userMessage = chatInput.value.trim();
  
    if (userMessage) {
      // Append user message
      const userMessageDiv = document.createElement("div");
      userMessageDiv.className = "message user";
      userMessageDiv.textContent = userMessage;
      chatDisplay.appendChild(userMessageDiv);
  
      // Clear input
      chatInput.value = "";
  
      // Simulate assistant response
      setTimeout(() => {
        const assistantMessageDiv = document.createElement("div");
        assistantMessageDiv.className = "message assistant";
        assistantMessageDiv.textContent = "This is an automated response.";
        chatDisplay.appendChild(assistantMessageDiv);
  
        // Scroll to the bottom of the chat display
        chatDisplay.scrollTop = chatDisplay.scrollHeight;
      }, 1000);
  
      // Scroll to the bottom of the chat display
      chatDisplay.scrollTop = chatDisplay.scrollHeight;
    }
  }
// Add this event listener to detect Enter and Shift + Enter
document.getElementById("chatInput").addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault(); // Prevents new line from being added
      sendMessage(); // Calls the sendMessage function
    }
  });
    